"""Live control loop for DRY_RUN=false.

Every LIVE_LOOP_INTERVAL_SECONDS (default 60 s):
  1. pull the last 60 minutes of rps / memory / queue from Prometheus (query_range, 1 m step) via httpx;
  2. forecast with PatchTST;
  3. read the target HPA, decide, and patch ``spec.minReplicas`` (AutoscalingV2Api);
  4. snapshot nodes / pods / PDBs / metrics-server usage, build an FFD consolidation plan and, when
     ENABLE_NODE_DRAIN=true, cordon + evict through the Eviction API (at most once per
     CONSOLIDATION_INTERVAL_MINUTES).
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from common.contracts import SEQ_LEN, temporal_encodings
from control_plane.config import Settings
from control_plane.consolidator import (
    WORKLOAD_POD_CPU_M,
    WORKLOAD_POD_MEM_MI,
    BinPackingConsolidator,
    LiveClusterAdapter,
    Pod,
)
from control_plane.engine import scaler_config_from
from control_plane.metrics import ControlPlaneMetrics
from control_plane.scaler import KubernetesActuator, ProactiveAutoscaler
from ml_engine.inference import TrafficForecaster

logger = logging.getLogger("control_plane.live")


class PrometheusTelemetrySource:
    def __init__(self, base_url: str, q_rps: str, q_memory: str, q_queue: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.queries = {"rps": q_rps, "memory_pressure_pct": q_memory, "queue_depth": q_queue}
        self.timeout = timeout

    def _range(self, client: httpx.Client, query: str, start: float, end: float) -> dict[int, float]:
        r = client.get(
            f"{self.base_url}/api/v1/query_range",
            params={"query": query, "start": start, "end": end, "step": "60s"},
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"prometheus error for {query!r}: {payload}")
        result = payload["data"]["result"]
        if not result:
            return {}
        return {int(float(ts)) // 60 * 60: float(v) for ts, v in result[0]["values"] if v not in ("NaN", "+Inf", "-Inf")}

    def fetch_window(self, minutes: int = SEQ_LEN) -> list[dict[str, Any]]:
        end = time.time()
        start = end - minutes * 60
        with httpx.Client(timeout=self.timeout) as client:
            series = {k: self._range(client, q, start, end) for k, q in self.queries.items()}
        stamps = sorted(set().union(*[set(s) for s in series.values()]))
        if not stamps:
            return []
        window: list[dict[str, Any]] = []
        last = {"rps": 0.0, "memory_pressure_pct": 0.0, "queue_depth": 0.0}
        for ts in stamps[-minutes:]:
            for k in last:
                if ts in series[k]:
                    last[k] = series[k][ts]  # forward-fill scrape gaps
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            window.append({
                "timestamp": dt,
                "rps": max(0.0, last["rps"]),
                "memory_pressure_pct": min(100.0, max(0.0, last["memory_pressure_pct"])),
                "queue_depth": max(0.0, last["queue_depth"]),
                **temporal_encodings(dt),
            })
        return window


class LiveController:
    def __init__(self, settings: Settings, forecaster: TrafficForecaster, metrics: ControlPlaneMetrics) -> None:
        self.settings = settings
        self.forecaster = forecaster
        self.metrics = metrics
        self.source = PrometheusTelemetrySource(
            settings.prometheus_url, settings.prom_query_rps, settings.prom_query_memory, settings.prom_query_queue
        )
        self.actuator = KubernetesActuator(False, settings.target_namespace, settings.target_hpa)
        self.autoscaler = ProactiveAutoscaler(scaler_config_from(settings))
        self.adapter = LiveClusterAdapter(
            settings.node_prices, settings.consolidation_window_minutes, settings.enable_node_drain
        )
        self.consolidator = BinPackingConsolidator(
            settings.utilization_ceiling_pct, settings.underutilization_pct, settings.consolidation_window_minutes
        )
        self._t0 = time.monotonic()
        self._last_drain = -1e18
        self.status: dict[str, Any] = {"state": "starting", "iterations": 0}

    def _workload_template(self, snap: Any) -> Pod:
        s = self.settings
        sample = next(
            (p for p in snap.pods if p.namespace == s.target_namespace and p.app == s.target_deployment), None
        )
        cpu = sample.cpu_request_m if sample else WORKLOAD_POD_CPU_M
        mem = sample.mem_request_mi if sample else WORKLOAD_POD_MEM_MI
        return Pod(
            name="forecast-reserve", namespace=s.target_namespace, app=s.target_deployment, node="",
            cpu_request_m=cpu, mem_request_mi=mem, cpu_usage_m=cpu * 0.8, mem_usage_mi=mem * 0.7,
        )

    def run_once(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        window = self.source.fetch_window(SEQ_LEN)
        if not window:
            raise RuntimeError("Prometheus returned no telemetry for the configured queries")
        forecast = self.forecaster.predict(window)
        self.metrics.observe_forecast(forecast)
        hpa = self.actuator.read_hpa()
        decision = self.autoscaler.decide(
            now=now,
            now_s=time.monotonic() - self._t0,
            forecast=forecast,
            current_rps=window[-1]["rps"],
            current_replicas=int(hpa["min_replicas"]),
            dry_run=False,
        )
        actuated, error = (False, None)
        if decision.desired_replicas != hpa["min_replicas"]:
            actuated, error = self.actuator.apply_min_replicas(decision.desired_replicas)
        decision = decision.model_copy(update={"actuated": actuated, "actuation_error": error})
        self.metrics.observe_decision(decision)

        snap = self.adapter.snapshot()
        reserve = max(0, decision.required_pods_p90 + decision.queue_drain_pods - int(hpa["current_replicas"]))
        plan, _ = self.consolidator.plan(snap, now, self._workload_template(snap), reserve, dry_run=False)
        drain_log: list[str] = []
        interval_s = self.settings.consolidation_interval_minutes * 60.0
        if plan.nodes_to_drain and time.monotonic() - self._last_drain >= interval_s:
            drain_log = self.adapter.execute(plan)
            if self.settings.enable_node_drain:
                plan = plan.model_copy(update={"executed": True})
                self._last_drain = time.monotonic()
        self.metrics.observe_plan(plan, snap.hourly_cost(), 0)
        self.status = {
            "state": "ok",
            "iterations": self.status.get("iterations", 0) + 1,
            "last_run": now.isoformat(),
            "window_points": len(window),
            "hpa": hpa,
            "forecast": forecast,
            "decision": decision.model_dump(mode="json"),
            "consolidation": plan.model_dump(mode="json"),
            "drain_log": drain_log,
        }
        return self.status

    async def loop(self) -> None:
        interval = self.settings.live_loop_interval_seconds
        logger.info("live control loop started (every %.0fs) for HPA %s/%s",
                    interval, self.settings.target_namespace, self.settings.target_hpa)
        while True:
            try:
                await asyncio.to_thread(self.run_once)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep the loop alive through transient API / Prometheus errors
                logger.exception("live control iteration failed")
                self.status = {
                    **self.status,
                    "state": "error",
                    "error": str(exc),
                    "last_error_at": (datetime.now(timezone.utc)).isoformat(),
                }
            await asyncio.sleep(interval)
