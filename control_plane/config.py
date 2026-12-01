"""Environment-driven settings for the control plane (12-factor style, no extra dependencies)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v not in (None, "") else default


def _float(name: str, default: float) -> float:
    v = os.getenv(name)
    return float(v) if v not in (None, "") else default


def _str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


DEFAULT_NODE_PRICES = {
    "c6i.xlarge": 0.17,
    "g5.xlarge": 1.006,
}


@dataclass
class Settings:
    # --- mode -------------------------------------------------------------------------
    dry_run: bool = field(default_factory=lambda: _bool("DRY_RUN", True))
    log_level: str = field(default_factory=lambda: _str("LOG_LEVEL", "INFO"))
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in _str("CORS_ORIGINS", "*").split(",") if o.strip()]
    )

    # --- target workload ------------------------------------------------------------------
    target_namespace: str = field(default_factory=lambda: _str("TARGET_NAMESPACE", "production"))
    target_deployment: str = field(default_factory=lambda: _str("TARGET_DEPLOYMENT", "web-api"))
    target_hpa: str = field(default_factory=lambda: _str("TARGET_HPA", "web-api"))

    # --- scaling guardrails ---------------------------------------------------------------
    pod_capacity_rps: float = field(default_factory=lambda: _float("POD_CAPACITY_RPS", 50.0))
    min_replicas: int = field(default_factory=lambda: _int("MIN_REPLICAS", 2))
    max_replicas: int = field(default_factory=lambda: _int("MAX_REPLICAS", 50))
    pod_warmup_seconds: float = field(default_factory=lambda: _float("POD_WARMUP_SECONDS", 45.0))
    scale_down_cooldown_seconds: float = field(default_factory=lambda: _float("SCALE_DOWN_COOLDOWN_SECONDS", 300.0))
    hpa_target_cpu_pct: float = field(default_factory=lambda: _float("HPA_TARGET_CPU_PCT", 80.0))

    # --- consolidation --------------------------------------------------------------------
    utilization_ceiling_pct: float = field(default_factory=lambda: _float("UTILIZATION_CEILING_PCT", 75.0))
    underutilization_pct: float = field(default_factory=lambda: _float("UNDERUTILIZATION_PCT", 30.0))
    consolidation_window_minutes: int = field(default_factory=lambda: _int("CONSOLIDATION_WINDOW_MINUTES", 15))
    consolidation_interval_minutes: int = field(default_factory=lambda: _int("CONSOLIDATION_INTERVAL_MINUTES", 10))
    auto_consolidate: bool = field(default_factory=lambda: _bool("AUTO_CONSOLIDATE", True))
    enable_node_drain: bool = field(default_factory=lambda: _bool("ENABLE_NODE_DRAIN", True))
    node_prices: dict[str, float] = field(
        default_factory=lambda: {**DEFAULT_NODE_PRICES, **json.loads(_str("NODE_PRICES_JSON", "{}"))}
    )

    # --- live (DRY_RUN=false) loop -------------------------------------------------------
    live_loop_enabled: bool = field(default_factory=lambda: _bool("LIVE_LOOP_ENABLED", True))
    live_loop_interval_seconds: float = field(default_factory=lambda: _float("LIVE_LOOP_INTERVAL_SECONDS", 60.0))
    prometheus_url: str = field(default_factory=lambda: _str("PROMETHEUS_URL", "http://prometheus:9090"))
    prom_query_rps: str = field(default_factory=lambda: _str("PROM_QUERY_RPS", "sum(sim_requests_per_second)"))
    prom_query_memory: str = field(
        default_factory=lambda: _str("PROM_QUERY_MEMORY", "avg(sim_memory_pressure_pct)")
    )
    prom_query_queue: str = field(default_factory=lambda: _str("PROM_QUERY_QUEUE", "sum(sim_queue_depth)"))

    # --- ML -------------------------------------------------------------------------------
    auto_train_on_startup: bool = field(default_factory=lambda: _bool("AUTO_TRAIN_ON_STARTUP", False))
    auto_train_epochs: int = field(default_factory=lambda: _int("AUTO_TRAIN_EPOCHS", 25))
    torch_threads: int = field(default_factory=lambda: _int("TORCH_THREADS", 2))

    # --- digital-twin simulation ------------------------------------------------------------
    sim_seed: int = field(default_factory=lambda: _int("SIM_SEED", 7))
    sim_start: datetime = field(
        default_factory=lambda: datetime.fromisoformat(_str("SIM_START", "2026-01-07T05:00:00"))
    )
    sim_flash_per_day: float = field(default_factory=lambda: _float("SIM_FLASH_PER_DAY", 0.5))
    sim_auto_step_seconds: float = field(default_factory=lambda: _float("SIM_AUTO_STEP_SECONDS", 0.0))
    sim_history_limit: int = field(default_factory=lambda: _int("SIM_HISTORY_LIMIT", 720))


settings = Settings()
