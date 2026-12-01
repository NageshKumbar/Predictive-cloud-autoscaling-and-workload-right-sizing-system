"""Single source of truth for every contract shared between modules.

data_pipeline, ml_engine, control_plane and the dashboard all agree on:
  * the 7-feature input layout fed to PatchTST (order matters: it is the tensor's last axis),
  * the 3 forecast targets, 2 horizons and 2 quantiles (the model's output tensor layout),
  * Prometheus metric names,
  * on-disk artifact paths.
Change something here and every module picks it up.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data_pipeline"
HISTORICAL_CSV_PATH: Path = DATA_DIR / "historical_telemetry.csv"
ARTIFACT_DIR: Path = PROJECT_ROOT / "ml_engine" / "artifacts"
CHECKPOINT_PATH: Path = ARTIFACT_DIR / "patchtst_forecaster.pt"
TRAINING_REPORT_PATH: Path = ARTIFACT_DIR / "training_report.json"
DASHBOARD_PATH: Path = PROJECT_ROOT / "dashboard" / "index.html"

# --------------------------------------------------------------------------------------
# Feature / tensor layout
# Model input:  (batch_size, SEQ_LEN=60, NUM_FEATURES=7)
# Model output: (batch_size, len(HORIZONS_MIN)=2, len(TARGET_COLUMNS)=3, len(QUANTILES)=2)
# --------------------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "rps",
    "memory_pressure_pct",
    "queue_depth",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]
TARGET_COLUMNS: list[str] = ["rps", "memory_pressure_pct", "queue_depth"]
TARGET_INDICES: list[int] = [FEATURE_COLUMNS.index(c) for c in TARGET_COLUMNS]
TEMPORAL_COLUMNS: list[str] = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]

# Heavy-tailed columns are log1p-transformed before standardisation. Quantiles are
# invariant under monotonic transforms, so P50/P90 learned in log space are still the
# P50/P90 of the raw signal after expm1.
LOG1P_COLUMNS: list[str] = ["queue_depth"]

SEQ_LEN: int = 60  # 60 one-minute samples of look-back
NUM_FEATURES: int = len(FEATURE_COLUMNS)
HORIZONS_MIN: list[int] = [5, 10]
HORIZON_KEYS: list[str] = [f"t_plus_{h}" for h in HORIZONS_MIN]
QUANTILES: list[float] = [0.5, 0.9]
QUANTILE_KEYS: list[str] = ["p50", "p90"]

# --------------------------------------------------------------------------------------
# Capacity model
# --------------------------------------------------------------------------------------
POD_CAPACITY_RPS: float = 50.0  # one ready pod serves 50 req/s at 100% of its CPU request
POD_COLD_START_SECONDS: float = 45.0

# --------------------------------------------------------------------------------------
# Prometheus metric names
# --------------------------------------------------------------------------------------
METRIC_SIM_RPS = "sim_requests_per_second"
METRIC_SIM_MEMORY = "sim_memory_pressure_pct"
METRIC_SIM_QUEUE = "sim_queue_depth"


def temporal_encodings(ts: datetime) -> dict[str, float]:
    """Cyclical hour-of-day and day-of-week encodings used by both training and inference."""
    hour = ts.hour + ts.minute / 60.0
    dow = ts.weekday() + hour / 24.0
    return {
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
    }
