"""Train the PatchTST quantile forecaster on simulated historical telemetry.

    python -m ml_engine.train                       # 25 epochs, defaults from the spec
    python -m ml_engine.train --epochs 10 --regenerate

Pipeline
  1. Load data_pipeline/historical_telemetry.csv (auto-generated if missing: 20,160 rows).
  2. Chronological 80/20 split; fit log1p+StandardScaler on the train rows only (no leakage).
  3. Sliding windows: 60-minute look-back -> targets at t+5 and t+10 for rps / memory / queue.
  4. AdamW + CosineAnnealingLR, gradient clipping, early stopping on validation loss.
  5. Validation metrics in original units: MAE, RMSE (P50) and P90 coverage %.
  6. Save checkpoint + scaler stats -> ml_engine/artifacts/patchtst_forecaster.pt
     and a JSON report -> ml_engine/artifacts/training_report.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from common.contracts import (
    CHECKPOINT_PATH,
    FEATURE_COLUMNS,
    HISTORICAL_CSV_PATH,
    HORIZON_KEYS,
    HORIZONS_MIN,
    QUANTILES,
    SEQ_LEN,
    TARGET_COLUMNS,
    TARGET_INDICES,
    TRAINING_REPORT_PATH,
)
from data_pipeline.simulator import load_or_generate_historical
from ml_engine.features import FeatureScaler
from ml_engine.model import PatchTST, PatchTSTConfig, QuantileHuberLoss

logger = logging.getLogger("ml_engine.train")

CHECKPOINT_FORMAT_VERSION = 1


class SlidingWindowDataset(Dataset):
    """Windows over a standardised (N, 7) array.

    Sample i: x = data[i : i+SEQ_LEN]                      -> (60, 7)
              y = data[e + h, TARGET_INDICES] for h in (5, 10), e = i+SEQ_LEN-1  -> (2, 3)
    """

    def __init__(self, data: np.ndarray, starts: np.ndarray) -> None:
        self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.starts = np.asarray(starts, dtype=np.int64)
        self.horizons = torch.tensor(HORIZONS_MIN, dtype=torch.long)
        self.targets = torch.tensor(TARGET_INDICES, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(self.starts[idx])
        end = i + SEQ_LEN - 1
        x = self.data[i : i + SEQ_LEN]
        y = self.data[end + self.horizons][:, self.targets]
        return x, y


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_splits(n_rows: int, train_frac: float = 0.8) -> tuple[int, np.ndarray, np.ndarray]:
    """Chronological split. A window belongs to train only if *all* its targets are in train rows;
    validation windows have every target in the held-out tail (inputs may look back across the boundary,
    which is legitimate — that history is known at forecast time)."""
    split_row = int(n_rows * train_frac)
    max_h = max(HORIZONS_MIN)
    all_starts = np.arange(0, n_rows - SEQ_LEN - max_h + 1)
    last_input = all_starts + SEQ_LEN - 1
    train_starts = all_starts[last_input + max_h < split_row]
    val_starts = all_starts[last_input + min(HORIZONS_MIN) >= split_row]
    return split_row, train_starts, val_starts


@torch.no_grad()
def evaluate(
    model: PatchTST,
    loader: DataLoader,
    loss_fn: QuantileHuberLoss,
    scaler: FeatureScaler,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n = 0
    preds, trues = [], []
    for x, y in loader:
        out = model(x)
        total_loss += float(loss_fn(out, y)) * x.shape[0]
        n += x.shape[0]
        preds.append(out.numpy())
        trues.append(y.numpy())
    pred = np.concatenate(preds)  # (N, H, T, Q) standardised
    true = np.concatenate(trues)  # (N, H, T)
    pred_raw = scaler.inverse_targets_axis(pred, target_axis=-2)
    true_raw = scaler.inverse_targets_axis(true, target_axis=-1)
    p50, p90 = pred_raw[..., 0], pred_raw[..., 1]

    per_target: dict[str, Any] = {}
    for t, col in enumerate(TARGET_COLUMNS):
        per_h = {}
        for h, hk in enumerate(HORIZON_KEYS):
            err = p50[:, h, t] - true_raw[:, h, t]
            per_h[hk] = {
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "p90_coverage_pct": float(np.mean(true_raw[:, h, t] <= p90[:, h, t]) * 100.0),
            }
        err_all = p50[:, :, t] - true_raw[:, :, t]
        per_target[col] = {
            "mae": float(np.mean(np.abs(err_all))),
            "rmse": float(np.sqrt(np.mean(err_all**2))),
            "p90_coverage_pct": float(np.mean(true_raw[:, :, t] <= p90[:, :, t]) * 100.0),
            "horizons": per_h,
        }
    rps_true = true_raw[:, :, 0]
    mape = float(np.mean(np.abs(p50[:, :, 0] - rps_true) / np.maximum(rps_true, 1.0)) * 100.0)
    return {
        "loss": total_loss / max(n, 1),
        "rps_mae": per_target["rps"]["mae"],
        "rps_rmse": per_target["rps"]["rmse"],
        "rps_mape_pct": mape,
        "rps_p90_coverage_pct": per_target["rps"]["p90_coverage_pct"],
        "p90_coverage_pct_all_targets": float(np.mean(true_raw <= p90) * 100.0),
        "per_target": per_target,
    }


def train_model(
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    days: int = 14,
    seed: int = 42,
    regenerate: bool = False,
    csv_path: Path | str = HISTORICAL_CSV_PATH,
    checkpoint_path: Path | str = CHECKPOINT_PATH,
    report_path: Path | str | None = TRAINING_REPORT_PATH,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Full training run. Returns the training report (also written to ``report_path``)."""
    set_seed(seed)
    t0 = time.perf_counter()

    df = load_or_generate_historical(csv_path, days=days, seed=seed, regenerate=regenerate)
    raw = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    split_row, train_starts, val_starts = build_splits(len(raw))
    scaler = FeatureScaler().fit(raw[:split_row])
    data = scaler.transform(raw)
    logger.info(
        "rows=%d split_row=%d train_windows=%d val_windows=%d",
        len(raw), split_row, len(train_starts), len(val_starts),
    )

    train_ds = SlidingWindowDataset(data, train_starts)
    val_ds = SlidingWindowDataset(data, val_starts)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    config = PatchTSTConfig()
    model = PatchTST(config)
    loss_fn = QuantileHuberLoss(QUANTILES)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)
    logger.info("PatchTST parameters: %d", model.count_parameters())

    best_state = copy.deepcopy(model.state_dict())
    best_val = math.inf
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    bad_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        ep_start = time.perf_counter()
        running, seen = 0.0, 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += float(loss) * x.shape[0]
            seen += x.shape[0]
        scheduler.step()
        train_loss = running / max(seen, 1)
        val = evaluate(model, val_loader, loss_fn, scaler)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_rps_mae": val["rps_mae"],
            "val_rps_rmse": val["rps_rmse"],
            "val_rps_p90_coverage_pct": val["rps_p90_coverage_pct"],
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.perf_counter() - ep_start,
        }
        history.append(record)
        logger.info(
            "epoch %02d/%d train_loss=%.4f val_loss=%.4f | rps MAE=%.2f RMSE=%.2f P90-cov=%.1f%% | %.1fs",
            epoch, epochs, train_loss, val["loss"], val["rps_mae"], val["rps_rmse"],
            val["rps_p90_coverage_pct"], record["seconds"],
        )
        improved = val["loss"] < best_val - 1e-4
        if improved:
            best_val = val["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = val
            bad_epochs = 0
        else:
            bad_epochs += 1
        if progress_callback is not None:
            progress_callback({**record, "best_epoch": best_epoch, "epochs": epochs})
        if bad_epochs >= patience:
            logger.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    model.load_state_dict(best_state)
    trained_at = datetime.now(timezone.utc).isoformat()
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "trained": True,
        "trained_at": trained_at,
        "model_state": model.state_dict(),
        "model_config": config.to_dict(),
        "scaler": scaler.to_dict(),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_columns": list(TARGET_COLUMNS),
        "horizons_min": list(HORIZONS_MIN),
        "quantiles": list(QUANTILES),
        "best_epoch": best_epoch,
        "val_metrics": {
            "rps_mae": best_metrics.get("rps_mae"),
            "rps_rmse": best_metrics.get("rps_rmse"),
            "rps_p90_coverage_pct": best_metrics.get("rps_p90_coverage_pct"),
            "p90_coverage_pct_all_targets": best_metrics.get("p90_coverage_pct_all_targets"),
        },
    }
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, ckpt)  # atomic swap so a hot-reloading API never reads a half-written file

    report = {
        "trained_at": trained_at,
        "checkpoint_path": str(ckpt),
        "rows": int(len(raw)),
        "train_windows": int(len(train_starts)),
        "val_windows": int(len(val_starts)),
        "parameters": model.count_parameters(),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "validation": best_metrics,
        "history": history,
        "duration_seconds": time.perf_counter() - t0,
    }
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2))
    logger.info(
        "saved %s | best epoch %d | rps MAE=%.2f RMSE=%.2f P90 coverage=%.1f%%",
        ckpt, best_epoch, best_metrics.get("rps_mae", float("nan")),
        best_metrics.get("rps_rmse", float("nan")), best_metrics.get("rps_p90_coverage_pct", float("nan")),
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Train the PatchTST quantile forecaster")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--regenerate", action="store_true", help="regenerate the historical CSV")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = auto)")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    report = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        days=args.days,
        seed=args.seed,
        regenerate=args.regenerate,
    )
    v = report["validation"]
    print(json.dumps({
        "best_epoch": report["best_epoch"],
        "val_rps_mae": round(v["rps_mae"], 3),
        "val_rps_rmse": round(v["rps_rmse"], 3),
        "val_rps_mape_pct": round(v["rps_mape_pct"], 2),
        "val_rps_p90_coverage_pct": round(v["rps_p90_coverage_pct"], 2),
        "val_p90_coverage_pct_all_targets": round(v["p90_coverage_pct_all_targets"], 2),
        "duration_seconds": round(report["duration_seconds"], 1),
        "checkpoint": report["checkpoint_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
