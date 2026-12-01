"""Cloud telemetry simulator.

Two modes share exactly the same generative dynamics (so the live stream is drawn from the
same distribution the forecaster was trained on):

  * offline: ``generate_historical`` -> 14 days x 1440 min = 20,160 rows written to
    ``data_pipeline/historical_telemetry.csv``;
  * live: ``TelemetrySimulator.next_point`` yields one point per simulated minute, and the
    ``stream`` CLI publishes it on a Prometheus ``/metrics`` endpoint.

Signals (4 correlated feature groups):
  1. ``rps``                 diurnal wave with an 80% overnight drop, weekend dip, AR(1) noise and
                             random 4x-6x flash-crowd surges;
  2. ``memory_pressure_pct`` saturating function of load + sawtooth leak drift reset by GC cycles
                             + backlog-induced pressure;
  3. ``queue_depth``         non-linear backlog that explodes when ``rps > current_capacity`` and
                             drains when capacity recovers;
  4. ``hour_sin/hour_cos/dow_sin/dow_cos`` cyclical calendar encodings.

CLI:
    python -m data_pipeline.simulator generate --days 14
    python -m data_pipeline.simulator stream --port 9100 --interval 1.0
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from prometheus_client import REGISTRY, CollectorRegistry, Gauge, start_http_server

from common.contracts import (
    FEATURE_COLUMNS,
    HISTORICAL_CSV_PATH,
    METRIC_SIM_MEMORY,
    METRIC_SIM_QUEUE,
    METRIC_SIM_RPS,
    POD_CAPACITY_RPS,
    temporal_encodings,
)

logger = logging.getLogger("data_pipeline.simulator")

MINUTES_PER_DAY = 1440
MAX_QUEUE_DEPTH = 250_000.0


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class SimulatorConfig:
    seed: int = 42
    start: datetime = datetime(2025, 12, 1, 0, 0)  # a Monday
    peak_rps: float = 420.0  # weekday daily peak (≈ 9 pods); a 5x surge at peak still fits in 50 pods
    peak_hour: float = 14.0
    overnight_drop: float = 0.80  # trough = 20% of peak
    weekend_factor: float = 0.72
    noise_pct: float = 0.035
    noise_ar: float = 0.80
    flash_crowds_per_day: float = 2.0
    flash_min_mult: float = 4.0
    flash_max_mult: float = 6.0
    pod_capacity_rps: float = POD_CAPACITY_RPS
    # Internal "legacy reactive" capacity model used when the caller does not pass a capacity.
    internal_capacity_lag_min: int = 3
    internal_capacity_headroom: float = 1.2
    internal_min_pods: int = 2
    internal_max_pods: int = 50


# --------------------------------------------------------------------------------------
# Traffic events (flash crowds and troughs)
# --------------------------------------------------------------------------------------
@dataclass
class TrafficEvent:
    """A multiplicative traffic perturbation.

    kind="flash_surge": factor rises smoothly from ~1 to ``magnitude`` over ``ramp`` minutes,
    holds, then decays exponentially. kind="overnight_drop": factor falls to
    ``1 - magnitude`` (e.g. magnitude=0.8 -> 20% of normal traffic), holds and recovers linearly.
    """

    kind: str
    start_minute: int
    magnitude: float
    ramp: int
    hold: int
    decay: int
    source: str = "random"

    @property
    def end_minute(self) -> int:
        return self.start_minute + self.ramp + self.hold + self.decay

    def active(self, minute: int) -> bool:
        return self.start_minute <= minute < self.end_minute

    def factor(self, minute: int) -> float:
        if not self.active(minute):
            return 1.0
        k = minute - self.start_minute
        if k < self.ramp:
            # (k+1) so the very first minute of the event already moves: the surge is "immediate".
            shape = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / max(self.ramp, 1)))
        elif k < self.ramp + self.hold:
            shape = 1.0
        else:
            d = (k - self.ramp - self.hold) / max(self.decay, 1)
            shape = math.exp(-3.5 * d) if self.kind == "flash_surge" else max(0.0, 1.0 - d)
        if self.kind == "flash_surge":
            return 1.0 + (self.magnitude - 1.0) * shape
        return 1.0 - self.magnitude * shape

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start_minute": self.start_minute,
            "end_minute": self.end_minute,
            "magnitude": self.magnitude,
            "ramp": self.ramp,
            "hold": self.hold,
            "decay": self.decay,
            "source": self.source,
        }


# --------------------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------------------
@dataclass
class _State:
    minute: int = 0
    ar_noise: float = 0.0
    leak: float = 0.0
    gc_threshold: float = 10.0
    queue: float = 0.0
    internal_pods: int = 2
    rps_history: deque = field(default_factory=lambda: deque(maxlen=16))


class TelemetrySimulator:
    """Stateful 1-minute-resolution telemetry generator."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.events: list[TrafficEvent] = []
        self.state = _State(gc_threshold=float(self.rng.uniform(6.0, 14.0)))

    # ---- time helpers ---------------------------------------------------------------
    @property
    def minute(self) -> int:
        return self.state.minute

    def timestamp_at(self, minute: int) -> datetime:
        return self.config.start + timedelta(minutes=minute)

    @property
    def now(self) -> datetime:
        return self.timestamp_at(self.state.minute)

    # ---- signal components ----------------------------------------------------------
    def diurnal_rps(self, ts: datetime) -> float:
        c = self.config
        hour = ts.hour + ts.minute / 60.0
        # Raised cosine peaking at peak_hour, minimum 12h later; exponent sharpens the night trough.
        daily = 0.5 * (1.0 + math.cos(2.0 * math.pi * (hour - c.peak_hour) / 24.0))
        shape = daily**1.5
        trough = c.peak_rps * (1.0 - c.overnight_drop)
        base = trough + (c.peak_rps - trough) * shape
        base *= 1.0 + 0.06 * math.sin(2.0 * math.pi * 2.0 * (hour - 9.0) / 24.0)  # lunch / evening harmonic
        if ts.weekday() >= 5:
            base *= c.weekend_factor
        return base

    def event_factor(self, minute: int) -> float:
        surge = 1.0
        drop = 1.0
        for ev in self.events:
            if not ev.active(minute):
                continue
            f = ev.factor(minute)
            if ev.kind == "flash_surge":
                surge = max(surge, f)
            else:
                drop = min(drop, f)
        return surge * drop

    def active_event(self, minute: int | None = None) -> TrafficEvent | None:
        m = self.state.minute if minute is None else minute
        for ev in reversed(self.events):
            if ev.active(m):
                return ev
        return None

    def _maybe_spawn_flash_crowd(self, minute: int) -> None:
        c = self.config
        if c.flash_crowds_per_day <= 0:
            return
        if any(ev.active(minute) and ev.kind == "flash_surge" for ev in self.events):
            return
        if self.rng.random() < c.flash_crowds_per_day / MINUTES_PER_DAY:
            self.events.append(
                TrafficEvent(
                    kind="flash_surge",
                    start_minute=minute,
                    magnitude=float(self.rng.uniform(c.flash_min_mult, c.flash_max_mult)),
                    ramp=int(self.rng.integers(3, 9)),
                    hold=int(self.rng.integers(8, 26)),
                    decay=int(self.rng.integers(8, 21)),
                    source="random",
                )
            )

    def inject_event(
        self,
        kind: str,
        magnitude: float | None = None,
        duration_minutes: int | None = None,
    ) -> TrafficEvent:
        """Start a surge / drop *now* (used by the dashboard & API)."""
        minute = self.state.minute
        if kind == "flash_surge":
            hold = duration_minutes if duration_minutes is not None else 15
            ev = TrafficEvent(
                kind="flash_surge",
                start_minute=minute,
                magnitude=float(magnitude if magnitude is not None else 5.0),
                ramp=5,
                hold=max(1, hold),
                decay=10,
                source="injected",
            )
        elif kind == "overnight_drop":
            hold = duration_minutes if duration_minutes is not None else 45
            ev = TrafficEvent(
                kind="overnight_drop",
                start_minute=minute,
                magnitude=float(min(0.95, magnitude if magnitude is not None else 0.8)),
                ramp=5,
                hold=max(1, hold),
                decay=15,
                source="injected",
            )
        else:
            raise ValueError(f"unknown event kind: {kind}")
        # An injected event replaces any active event of the same kind.
        self.events = [e for e in self.events if not (e.kind == kind and e.active(minute))]
        self.events.append(ev)
        return ev

    def _prune_events(self) -> None:
        m = self.state.minute
        self.events = [e for e in self.events if e.end_minute > m - 5]

    # ---- capacity model (used when the caller does not supply capacity) ------------------
    def _internal_capacity(self) -> float:
        return self.state.internal_pods * self.config.pod_capacity_rps

    def _update_internal_capacity(self) -> None:
        c = self.config
        hist = self.state.rps_history
        if len(hist) <= c.internal_capacity_lag_min:
            lagged = hist[0] if hist else 0.0
        else:
            lagged = hist[-1 - c.internal_capacity_lag_min]
        target = math.ceil(lagged * c.internal_capacity_headroom / c.pod_capacity_rps)
        target = int(min(c.internal_max_pods, max(c.internal_min_pods, target)))
        pods = self.state.internal_pods
        if target > pods:
            pods = min(target, pods * 2 + 1)  # at most ~double per minute
        elif target < pods:
            pods = max(target, int(math.floor(pods * 0.9)))  # gentle scale-in
        self.state.internal_pods = pods

    # ---- main generator ---------------------------------------------------------------------
    def next_point(self, current_capacity: float | None = None) -> dict[str, Any]:
        """Generate the telemetry sample for the current minute, then advance the clock.

        ``current_capacity`` (req/s) is the serving capacity of the real/simulated deployment.
        When ``None`` an internal lagging-reactive capacity model is used (offline dataset mode).
        """
        c = self.config
        s = self.state
        minute = s.minute
        ts = self.timestamp_at(minute)
        self._maybe_spawn_flash_crowd(minute)

        # 1) RPS -----------------------------------------------------------------------------
        s.ar_noise = c.noise_ar * s.ar_noise + float(self.rng.normal(0.0, c.noise_pct))
        rps = self.diurnal_rps(ts) * self.event_factor(minute) * (1.0 + s.ar_noise)
        rps += float(self.rng.normal(0.0, 0.01 * c.peak_rps))
        rps = max(1.0, rps)
        s.rps_history.append(rps)

        # 2) Queue depth (non-linear backlog when demand exceeds capacity) -------------------
        capacity = float(current_capacity) if current_capacity is not None else self._internal_capacity()
        capacity = max(capacity, 1.0)
        excess = rps - capacity
        if excess > 0:
            # Backlog grows super-linearly: retries & timeouts amplify the overload.
            s.queue += excess * 60.0 * (1.0 + 0.5 * excess / capacity)
        else:
            s.queue = max(0.0, s.queue + excess * 60.0 * 0.8)
        s.queue = min(s.queue, MAX_QUEUE_DEPTH)
        utilisation = min(rps / capacity, 3.0)
        jitter = float(self.rng.poisson(max(0.05, 40.0 * utilisation**4)))
        queue_depth = s.queue + jitter

        # 3) Memory pressure (load-correlated + sawtooth leak/GC + backlog pressure) ---------
        load = rps / c.peak_rps
        leak_rate = 0.035 * (0.6 + 0.4 * min(load, 3.0))
        s.leak += leak_rate
        if s.leak >= s.gc_threshold:
            s.leak *= 0.1  # major GC / pod recycle
            s.gc_threshold = float(self.rng.uniform(6.0, 14.0))
        mem = 28.0 + 30.0 * (1.0 - math.exp(-1.2 * load)) + s.leak
        mem += 8.0 * min(1.0, s.queue / 20_000.0)
        mem += float(self.rng.normal(0.0, 0.6))
        mem = float(min(99.0, max(3.0, mem)))

        point: dict[str, Any] = {
            "timestamp": ts,
            "rps": float(rps),
            "memory_pressure_pct": mem,
            "queue_depth": float(queue_depth),
            **temporal_encodings(ts),
            "capacity_rps": float(capacity),
            "event": (ev.kind if (ev := self.active_event(minute)) else None),
        }

        self._update_internal_capacity()
        s.minute += 1
        if s.minute % 60 == 0:
            self._prune_events()
        return point

    def warmup(self, minutes: int, current_capacity: float | None = None) -> list[dict[str, Any]]:
        return [self.next_point(current_capacity) for _ in range(minutes)]


# --------------------------------------------------------------------------------------
# Offline dataset
# --------------------------------------------------------------------------------------
def generate_historical(
    days: int = 14,
    seed: int = 42,
    path: Path | str | None = HISTORICAL_CSV_PATH,
    config: SimulatorConfig | None = None,
) -> pd.DataFrame:
    """Generate ``days * 1440`` rows (20,160 for 14 days) and optionally write them to CSV."""
    cfg = config or SimulatorConfig(seed=seed)
    sim = TelemetrySimulator(cfg)
    rows = []
    for _ in range(days * MINUTES_PER_DAY):
        p = sim.next_point(None)
        rows.append(p)
    df = pd.DataFrame(rows)
    df["is_flash_event"] = (df["event"] == "flash_surge").astype(int)
    df = df.drop(columns=["event"])
    df = df[["timestamp", *FEATURE_COLUMNS, "capacity_rps", "is_flash_event"]]
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info("wrote %d rows to %s", len(df), out)
    return df


def load_or_generate_historical(
    path: Path | str = HISTORICAL_CSV_PATH,
    days: int = 14,
    seed: int = 42,
    regenerate: bool = False,
) -> pd.DataFrame:
    p = Path(path)
    if regenerate or not p.exists():
        logger.info("historical telemetry missing (or regenerate requested) -> generating %d days", days)
        return generate_historical(days=days, seed=seed, path=p)
    df = pd.read_csv(p, parse_dates=["timestamp"])
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        logger.warning("CSV %s is missing %s -> regenerating", p, missing)
        return generate_historical(days=days, seed=seed, path=p)
    return df


# --------------------------------------------------------------------------------------
# Prometheus exposition
# --------------------------------------------------------------------------------------
class SimulatorMetrics:
    """Prometheus gauges for the simulated service (names come from common.contracts)."""

    def __init__(self, registry: CollectorRegistry = REGISTRY) -> None:
        self.rps = Gauge(METRIC_SIM_RPS, "Simulated incoming requests per second", registry=registry)
        self.memory = Gauge(METRIC_SIM_MEMORY, "Simulated memory pressure percentage", registry=registry)
        self.queue = Gauge(METRIC_SIM_QUEUE, "Simulated request backlog (queued requests)", registry=registry)
        self.capacity = Gauge("sim_capacity_rps", "Serving capacity used for queue dynamics", registry=registry)
        self.event_active = Gauge(
            "sim_traffic_event_active", "1 while a flash surge / trough event is active", ["kind"], registry=registry
        )

    def update(self, point: dict[str, Any]) -> None:
        self.rps.set(point["rps"])
        self.memory.set(point["memory_pressure_pct"])
        self.queue.set(point["queue_depth"])
        self.capacity.set(point.get("capacity_rps", 0.0))
        for kind in ("flash_surge", "overnight_drop"):
            self.event_active.labels(kind=kind).set(1.0 if point.get("event") == kind else 0.0)


def run_stream(port: int, interval: float, flash_per_day: float, seed: int) -> None:
    """Live streaming mode: one simulated minute every ``interval`` real seconds."""
    start = datetime.now().replace(second=0, microsecond=0)
    sim = TelemetrySimulator(SimulatorConfig(seed=seed, start=start, flash_crowds_per_day=flash_per_day))
    metrics = SimulatorMetrics()
    start_http_server(port)
    logger.info("streaming simulated telemetry on :%d/metrics (1 sim-minute every %.2fs)", port, interval)
    while True:
        p = sim.next_point(None)
        metrics.update(p)
        logger.info(
            "%s rps=%.1f mem=%.1f%% queue=%.0f event=%s",
            p["timestamp"].isoformat(),
            p["rps"],
            p["memory_pressure_pct"],
            p["queue_depth"],
            p["event"],
        )
        time.sleep(interval)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Cloud telemetry simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write the offline historical CSV")
    g.add_argument("--days", type=int, default=14)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", type=str, default=str(HISTORICAL_CSV_PATH))
    s = sub.add_parser("stream", help="serve live telemetry on a Prometheus endpoint")
    s.add_argument("--port", type=int, default=9100)
    s.add_argument("--interval", type=float, default=1.0, help="real seconds per simulated minute")
    s.add_argument("--flash-per-day", type=float, default=2.0)
    s.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.cmd == "generate":
        df = generate_historical(days=args.days, seed=args.seed, path=args.out)
        print(f"generated {len(df)} rows -> {args.out}")
        print(df[["rps", "memory_pressure_pct", "queue_depth"]].describe().round(2).to_string())
    else:
        run_stream(args.port, args.interval, args.flash_per_day, args.seed)


if __name__ == "__main__":
    main()
