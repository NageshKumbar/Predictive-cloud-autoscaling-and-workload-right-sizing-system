"""Low-latency forecasting service wrapper.

``TrafficForecaster`` loads ``ml_engine/artifacts/patchtst_forecaster.pt`` at startup. If the
checkpoint is missing, corrupt, or from an incompatible feature contract, it still initialises and
warms up a PatchTST network (so tensor shapes are validated at boot) but serves forecasts from
a statistical fallback (damped-trend extrapolation with residual-based P90 bands). The API therefore
never crashes on first boot, and ``model_source`` tells callers which path produced the numbers.

``predict(window: list[dict]) -> dict`` returns::

    {
      "t_plus_5":  {"rps": {"p50": .., "p90": ..}, "memory_pressure_pct": {...}, "queue_depth": {...}},
      "t_plus_10": {...},
      "inference_latency_ms": 1.7,
      "model_source": "patchtst" | "heuristic_fallback",
      "model_trained_at": "...",
    }
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.contracts import (
    CHECKPOINT_PATH,
    FEATURE_COLUMNS,
    HORIZON_KEYS,
    HORIZONS_MIN,
    QUANTILE_KEYS,
    SEQ_LEN,
    TARGET_COLUMNS,
    TARGET_INDICES,
)
from ml_engine.features import FeatureScaler, points_to_matrix
from ml_engine.model import PatchTST, PatchTSTConfig

logger = logging.getLogger("ml_engine.inference")

Z_90 = 1.2815515655446004  # standard-normal 90th percentile


class TrafficForecaster:
    def __init__(self, checkpoint_path: Path | str = CHECKPOINT_PATH, num_threads: int = 2) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._lock = threading.RLock()
        torch.set_num_threads(max(1, num_threads))
        self.model: PatchTST = PatchTST(PatchTSTConfig())
        self.scaler = FeatureScaler()
        self.is_trained = False
        self.trained_at: str | None = None
        self.val_metrics: dict[str, Any] = {}
        self.load_error: str | None = None
        self.last_latency_ms: float = 0.0
        self.load()

    # ------------------------------------------------------------------------------------
    def load(self) -> bool:
        """(Re)load weights. Returns True when trained weights are active."""
        with self._lock:
            if not self.checkpoint_path.exists():
                self._init_fallback(f"checkpoint not found at {self.checkpoint_path}")
                return False
            try:
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
                if list(ckpt.get("feature_columns", [])) != FEATURE_COLUMNS:
                    raise ValueError("checkpoint feature contract does not match common.contracts")
                if list(ckpt.get("target_columns", [])) != TARGET_COLUMNS:
                    raise ValueError("checkpoint target contract does not match common.contracts")
                model = PatchTST(PatchTSTConfig.from_dict(ckpt["model_config"]))
                model.load_state_dict(ckpt["model_state"])
                model.eval()
                self.model = model
                self.scaler = FeatureScaler.from_dict(ckpt["scaler"])
                self.is_trained = bool(ckpt.get("trained", True))
                self.trained_at = ckpt.get("trained_at")
                self.val_metrics = dict(ckpt.get("val_metrics", {}))
                self.load_error = None
                self._warmup()
                logger.info("loaded PatchTST checkpoint %s (trained_at=%s)", self.checkpoint_path, self.trained_at)
                return self.is_trained
            except Exception as exc:  # corrupt / incompatible checkpoint must not take the API down
                logger.exception("failed to load checkpoint; using fallback")
                self._init_fallback(f"checkpoint load failed: {exc}")
                return False

    def _init_fallback(self, reason: str) -> None:
        torch.manual_seed(0)
        self.model = PatchTST(PatchTSTConfig())
        self.model.eval()
        self.scaler = FeatureScaler()
        self.is_trained = False
        self.trained_at = None
        self.val_metrics = {}
        self.load_error = reason
        logger.warning("forecaster running in heuristic fallback mode: %s", reason)
        self._warmup()

    def _warmup(self) -> None:
        """Exercise the full predict path once so the first real request pays no one-time costs
        (torch kernel selection, numpy.linalg lazy import used by the fallback, allocator growth)."""
        dummy = np.ones((SEQ_LEN, len(FEATURE_COLUMNS)), dtype=np.float64)
        dummy[:, 0] = np.linspace(100.0, 160.0, SEQ_LEN)
        with torch.inference_mode():
            for _ in range(2):
                self.model(torch.from_numpy(self.scaler.transform(dummy)).unsqueeze(0))
        self._heuristic(dummy)

    @property
    def model_source(self) -> str:
        return "patchtst" if self.is_trained else "heuristic_fallback"

    def status(self) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "is_trained": self.is_trained,
            "trained_at": self.trained_at,
            "checkpoint_path": str(self.checkpoint_path),
            "parameters": self.model.count_parameters(),
            "val_metrics": self.val_metrics,
            "load_error": self.load_error,
            "last_latency_ms": self.last_latency_ms,
        }

    # ------------------------------------------------------------------------------------
    def predict(self, window: list[dict[str, Any]]) -> dict[str, Any]:
        raw = points_to_matrix(window, SEQ_LEN)  # (60, 7) raw units
        with self._lock:
            t0 = time.perf_counter()
            if self.is_trained:
                x = torch.from_numpy(self.scaler.transform(raw)).unsqueeze(0)  # (1, 60, 7)
                with torch.inference_mode():
                    out = self.model(x)[0].numpy()  # (H, T, Q) standardised
                values = self.scaler.inverse_targets_axis(out, target_axis=-2)
            else:
                values = self._heuristic(raw)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = latency_ms
            source = self.model_source
            trained_at = self.trained_at

        # The P90 of a non-negative quantity cannot sit below its own P50.
        values[..., 1] = np.maximum(values[..., 1], values[..., 0])
        result: dict[str, Any] = {}
        for h, hk in enumerate(HORIZON_KEYS):
            result[hk] = {
                col: {qk: float(values[h, t, q]) for q, qk in enumerate(QUANTILE_KEYS)}
                for t, col in enumerate(TARGET_COLUMNS)
            }
        result["inference_latency_ms"] = round(latency_ms, 3)
        result["model_source"] = source
        result["model_trained_at"] = trained_at
        return result

    @staticmethod
    def _heuristic(raw: np.ndarray) -> np.ndarray:
        """Damped linear-trend extrapolation over the last 15 minutes with residual-scaled P90."""
        out = np.zeros((len(HORIZONS_MIN), len(TARGET_COLUMNS), 2), dtype=np.float64)
        recent = raw[-15:]
        tt = np.arange(len(recent), dtype=np.float64)
        for t, fidx in enumerate(TARGET_INDICES):
            y = recent[:, fidx]
            slope, intercept = np.polyfit(tt, y, 1) if np.ptp(y) > 1e-9 else (0.0, float(y[-1]))
            resid = y - (slope * tt + intercept)
            sigma = float(np.std(resid)) + 0.05 * abs(float(y[-1])) + 1e-6
            last = float(y[-1])
            for h, horizon in enumerate(HORIZONS_MIN):
                damped = slope * horizon * 0.7
                p50 = max(0.0, last + damped)
                p90 = p50 + Z_90 * sigma * math.sqrt(horizon / 5.0)
                if TARGET_COLUMNS[t] == "memory_pressure_pct":
                    p50, p90 = min(p50, 100.0), min(p90, 100.0)
                out[h, t, 0], out[h, t, 1] = p50, p90
        return out


_default: TrafficForecaster | None = None
_default_lock = threading.Lock()


def get_forecaster() -> TrafficForecaster:
    """Process-wide singleton used by the control plane."""
    global _default
    with _default_lock:
        if _default is None:
            _default = TrafficForecaster()
        return _default
