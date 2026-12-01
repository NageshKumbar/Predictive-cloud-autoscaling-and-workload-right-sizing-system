"""Feature preprocessing shared by training and inference (guarantees identical transforms)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

import numpy as np
from sklearn.preprocessing import StandardScaler

from common.contracts import (
    FEATURE_COLUMNS,
    LOG1P_COLUMNS,
    SEQ_LEN,
    TARGET_COLUMNS,
    TARGET_INDICES,
    TEMPORAL_COLUMNS,
    temporal_encodings,
)

LOG1P_INDICES = [FEATURE_COLUMNS.index(c) for c in LOG1P_COLUMNS]


class FeatureScaler:
    """log1p on heavy-tailed columns, then z-score standardisation (fit on the train split only)."""

    def __init__(self, mean: Iterable[float] | None = None, scale: Iterable[float] | None = None) -> None:
        self.mean = np.asarray(mean if mean is not None else np.zeros(len(FEATURE_COLUMNS)), dtype=np.float64)
        self.scale = np.asarray(scale if scale is not None else np.ones(len(FEATURE_COLUMNS)), dtype=np.float64)

    @staticmethod
    def _log_transform(x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=np.float64, copy=True)
        x[..., LOG1P_INDICES] = np.log1p(np.clip(x[..., LOG1P_INDICES], 0.0, None))
        return x

    def fit(self, raw: np.ndarray) -> "FeatureScaler":
        sk = StandardScaler().fit(self._log_transform(raw))
        self.mean = sk.mean_.astype(np.float64)
        self.scale = np.where(sk.scale_ < 1e-8, 1.0, sk.scale_).astype(np.float64)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return ((self._log_transform(raw) - self.mean) / self.scale).astype(np.float32)

    def inverse_targets(self, scaled: np.ndarray) -> np.ndarray:
        """Inverse-transform an array whose last axis indexes TARGET_COLUMNS."""
        return self.inverse_targets_axis(scaled, target_axis=-1)

    def inverse_targets_axis(self, scaled: np.ndarray, target_axis: int) -> np.ndarray:
        arr = np.moveaxis(np.asarray(scaled, dtype=np.float64), target_axis, -1)
        mean = self.mean[TARGET_INDICES]
        scale = self.scale[TARGET_INDICES]
        out = arr * scale + mean
        for j, col in enumerate(TARGET_COLUMNS):
            if col in LOG1P_COLUMNS:
                out[..., j] = np.expm1(np.clip(out[..., j], None, 20.0))
        out = np.clip(out, 0.0, None)
        mem_j = TARGET_COLUMNS.index("memory_pressure_pct")
        out[..., mem_j] = np.clip(out[..., mem_j], 0.0, 100.0)
        return np.moveaxis(out, -1, target_axis)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "columns": list(FEATURE_COLUMNS)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureScaler":
        return cls(mean=d["mean"], scale=d["scale"])


def _coerce_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value))
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    return None


def points_to_matrix(window: list[dict[str, Any]], seq_len: int = SEQ_LEN) -> np.ndarray:
    """Convert telemetry dicts into a raw (seq_len, 7) matrix.

    * Missing calendar encodings are derived from ``timestamp``.
    * Windows shorter than ``seq_len`` are left-padded by repeating the oldest sample.
    * Windows longer than ``seq_len`` keep the most recent ``seq_len`` samples.
    """
    if not window:
        raise ValueError("telemetry window must contain at least one point")
    rows: list[list[float]] = []
    for p in window[-seq_len:]:
        rec = dict(p)
        if any(rec.get(c) is None for c in TEMPORAL_COLUMNS):
            ts = _coerce_timestamp(rec.get("timestamp")) or datetime.now()
            rec.update(temporal_encodings(ts))
        rows.append([float(rec.get(c, 0.0) or 0.0) for c in FEATURE_COLUMNS])
    mat = np.asarray(rows, dtype=np.float64)
    if mat.shape[0] < seq_len:
        pad = np.repeat(mat[:1], seq_len - mat.shape[0], axis=0)
        mat = np.concatenate([pad, mat], axis=0)
    return mat
