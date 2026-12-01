"""Digital-twin simulation engine behind POST /simulation/step.

One step = one simulated minute:
  1. the telemetry simulator produces the next minute of traffic (queue dynamics use the proactive
     deployment's real serving capacity);
  2. both arms (reactive HPA vs. proactive) are ticked every 15 s through that minute with linearly
     interpolated RPS, modelling 45 s cold starts, dropped requests and idle pod-minutes;
  3. PatchTST forecasts t+5/t+10 from the last 60 minutes;
  4. the proactive autoscaler patches the proactive arm's minReplicas;
  5. the simulated cluster schedules the workload's pods, records node utilisation and runs the
     FFD consolidator (auto-executing the plan every CONSOLIDATION_INTERVAL_MINUTES when enabled);
  6. KPIs, Prometheus gauges and the chart history are updated.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from datetime import datetime, timedelta
from typing import Any

from common.contracts import SEQ_LEN
from control_plane.config import Settings
from control_plane.consolidator import (
    WORKLOAD_POD_CPU_M,
    WORKLOAD_POD_MEM_MI,
    BinPackingConsolidator,
    ClusterSimulator,
    Pod,
    node_states,
)
from control_plane.metrics import ControlPlaneMetrics
from control_plane.scaler import HPATwin, KubernetesActuator, ProactiveAutoscaler, ScalerConfig
from control_plane.schemas import (
    ConsolidationPlan,
    ForecastResponse,
    HistoryPoint,
    KPISet,
    ScalingDecision,
    SimulationState,
    SimulationStepMetrics,
    TelemetryPoint,
    TrafficEventInfo,
)
from data_pipeline.simulator import SimulatorConfig, SimulatorMetrics, TelemetrySimulator, TrafficEvent
from ml_engine.inference import TrafficForecaster

logger = logging.getLogger("control_plane.engine")

WARMUP_MINUTES = 120
TICKS_PER_MINUTE = 4  # HPA sync period = 15 s
TELEMETRY_FIELDS = set(TelemetryPoint.model_fields)


def scaler_config_from(settings: Settings) -> ScalerConfig:
    return ScalerConfig(
        pod_capacity_rps=settings.pod_capacity_rps,
        min_replicas=settings.min_replicas,
        max_replicas=settings.max_replicas,
        warmup_seconds=settings.pod_warmup_seconds,
        scale_down_cooldown_seconds=settings.scale_down_cooldown_seconds,
        hpa_target_cpu_pct=settings.hpa_target_cpu_pct,
    )


class SimulationEngine:
    def __init__(
        self,
        settings: Settings,
        forecaster: TrafficForecaster,
        metrics: ControlPlaneMetrics,
        sim_metrics: SimulatorMetrics,
    ) -> None:
        self.settings = settings
        self.forecaster = forecaster
        self.metrics = metrics
        self.sim_metrics = sim_metrics
        self.lock = threading.RLock()
        self.reset()

    # ------------------------------------------------------------------------------------
    def reset(self) -> SimulationStepMetrics:
        with self.lock:
            s = self.settings
            self.scaler_config = scaler_config_from(s)
            self.simulator = TelemetrySimulator(
                SimulatorConfig(
                    seed=s.sim_seed,
                    start=s.sim_start - timedelta(minutes=WARMUP_MINUTES),
                    flash_crowds_per_day=s.sim_flash_per_day,
                    pod_capacity_rps=s.pod_capacity_rps,
                )
            )
            # Do not let a random flash crowd fire during warm-up.
            flash_rate = self.simulator.config.flash_crowds_per_day
            self.simulator.config.flash_crowds_per_day = 0.0
            warm = self.simulator.warmup(WARMUP_MINUTES)
            self.simulator.config.flash_crowds_per_day = flash_rate

            self.telemetry: deque[dict[str, Any]] = deque(warm, maxlen=1440)
            last = warm[-1]
            initial = self.scaler_config.clamp(math.ceil(last["rps"] * 1.25 / s.pod_capacity_rps))
            self.reactive = HPATwin("reactive", self.scaler_config, initial)
            self.proactive = HPATwin("proactive", self.scaler_config, initial, min_replicas=initial)
            self.autoscaler = ProactiveAutoscaler(self.scaler_config)
            self.actuator = KubernetesActuator(dry_run=True, namespace=s.target_namespace, hpa_name=s.target_hpa)
            self.cluster = ClusterSimulator(
                workload_app=s.target_deployment,
                workload_namespace=s.target_namespace,
                initial_workload_pods=initial,
                prices=s.node_prices,
                window_minutes=s.consolidation_window_minutes,
            )
            self.consolidator = BinPackingConsolidator(
                utilization_ceiling_pct=s.utilization_ceiling_pct,
                underutilization_pct=s.underutilization_pct,
                window_minutes=s.consolidation_window_minutes,
            )
            self.step_count = 0
            self.sim_seconds = 0.0
            self.forecast_for_minute: dict[int, tuple[float, float]] = {}
            self.chart_history: deque[HistoryPoint] = deque(maxlen=s.sim_history_limit)
            self.log: deque[str] = deque(maxlen=60)
            self.nodes_consolidated = 0
            self.cum_baseline_cost = 0.0
            self.cum_actual_cost = 0.0
            # First automatic drain happens one interval after reset, so the plan is visible first.
            self.last_consolidation_step = 0
            self.last_injected: TrafficEvent | None = None
            self.current = self._observe_and_decide(last, initial_step=True)
            self._log(f"simulation reset at {last['timestamp']:%a %H:%M} with {initial} pods per arm")
            return self.current

    def _log(self, msg: str) -> None:
        stamp = self.telemetry[-1]["timestamp"].strftime("%a %H:%M") if self.telemetry else "--"
        self.log.append(f"[{stamp}] {msg}")

    # ------------------------------------------------------------------------------------
    def step(self, steps: int = 1) -> SimulationStepMetrics:
        with self.lock:
            for _ in range(steps):
                self.current = self._advance_one()
            return self.current

    def _advance_one(self) -> SimulationStepMetrics:
        prev_rps = self.telemetry[-1]["rps"]
        point = self.simulator.next_point(current_capacity=max(self.proactive.capacity_rps(), 1.0))
        self.reactive.dropped_step = 0.0
        self.proactive.dropped_step = 0.0
        dt = 60.0 / TICKS_PER_MINUTE
        for k in range(1, TICKS_PER_MINUTE + 1):
            t = self.sim_seconds + k * dt
            rps_k = prev_rps + (point["rps"] - prev_rps) * k / TICKS_PER_MINUTE
            self.reactive.tick(t, rps_k, dt)
            self.proactive.tick(t, rps_k, dt)
        self.reactive.close_minute()
        self.proactive.close_minute()
        self.sim_seconds += 60.0
        self.step_count += 1
        self.telemetry.append(point)
        return self._observe_and_decide(point)

    def _observe_and_decide(self, point: dict[str, Any], initial_step: bool = False) -> SimulationStepMetrics:
        s = self.settings
        now: datetime = point["timestamp"]
        self.sim_metrics.update(point)

        # ---- forecast ---------------------------------------------------------------------
        window = list(self.telemetry)[-SEQ_LEN:]
        forecast = self.forecaster.predict(window)
        self.metrics.observe_forecast(forecast)
        step = self.step_count
        self.forecast_for_minute[step + 5] = (forecast["t_plus_5"]["rps"]["p50"], forecast["t_plus_5"]["rps"]["p90"])
        self.forecast_for_minute.pop(step - 30, None)

        # ---- proactive decision -> patch proactive arm's minReplicas --------------------
        decision: ScalingDecision = self.autoscaler.decide(
            now=now,
            now_s=self.sim_seconds,
            forecast=forecast,
            current_rps=point["rps"],
            current_replicas=self.proactive.min_replicas,
            dry_run=True,
        )
        self.proactive.set_min_replicas(decision.desired_replicas)
        self.actuator.apply_min_replicas(decision.desired_replicas)
        self.metrics.observe_decision(decision)
        if decision.action != "hold" and not initial_step:
            self._log(f"proactive {decision.action}: minReplicas {decision.current_replicas} -> "
                      f"{decision.desired_replicas} ({decision.reason})")

        # ---- cluster + consolidation --------------------------------------------------------
        self.cluster.sync_workload(self.proactive.pool.total, point["rps"], point["memory_pressure_pct"])
        self.cluster.update_usage(point["rps"], point["memory_pressure_pct"])
        for ev in list(self.cluster.events):
            self._log(ev)
        self.cluster.events.clear()

        snap = self.cluster.snapshot
        workload_now = len(self.cluster.workload_pods())
        reserve = max(0, decision.required_pods_p90 + decision.queue_drain_pods - workload_now)
        template = Pod(
            name="forecast-reserve", namespace=s.target_namespace, app=s.target_deployment, node="",
            cpu_request_m=WORKLOAD_POD_CPU_M, mem_request_mi=WORKLOAD_POD_MEM_MI,
            cpu_usage_m=WORKLOAD_POD_CPU_M * 0.8, mem_usage_mi=WORKLOAD_POD_MEM_MI * 0.7,
        )
        plan, annotations = self.consolidator.plan(snap, now, template, reserve, dry_run=True)
        due = self.step_count - self.last_consolidation_step >= s.consolidation_interval_minutes
        if s.auto_consolidate and plan.nodes_to_drain and due and not initial_step:
            drained = self.cluster.execute(plan)
            self.nodes_consolidated += drained
            self.last_consolidation_step = self.step_count
            plan = plan.model_copy(update={"executed": True})
            for ev in list(self.cluster.events):
                self._log(ev)
            self.cluster.events.clear()
            _, annotations = self.consolidator.plan(snap, now, template, reserve, dry_run=True)
        hourly_cost = snap.hourly_cost()
        if not initial_step:
            self.cum_baseline_cost += self.cluster.baseline_hourly_cost / 60.0
            self.cum_actual_cost += hourly_cost / 60.0
        self.metrics.observe_plan(plan, hourly_cost, self.nodes_consolidated)

        reactive_state = self.reactive.state()
        proactive_state = self.proactive.state()
        self.metrics.observe_arm(reactive_state)
        self.metrics.observe_arm(proactive_state)

        # ---- KPIs ---------------------------------------------------------------------------
        base = self.cluster.baseline_hourly_cost
        node_savings_pct = (
            (1.0 - self.cum_actual_cost / self.cum_baseline_cost) * 100.0
            if self.cum_baseline_cost > 0 else (1.0 - hourly_cost / base) * 100.0
        )
        pod_saved_pct = (
            (1.0 - proactive_state.pod_minutes_total / reactive_state.pod_minutes_total) * 100.0
            if reactive_state.pod_minutes_total > 0 else 0.0
        )
        kpis = KPISet(
            dropped_requests_prevented=round(
                max(0.0, reactive_state.dropped_requests_total - proactive_state.dropped_requests_total), 1
            ),
            reactive_dropped_requests=reactive_state.dropped_requests_total,
            proactive_dropped_requests=proactive_state.dropped_requests_total,
            cost_savings_pct=round(node_savings_pct, 2),
            node_cost_savings_pct=round((1.0 - hourly_cost / base) * 100.0, 2),
            pod_minutes_saved_pct=round(pod_saved_pct, 2),
            inference_latency_ms=forecast["inference_latency_ms"],
            nodes_consolidated=self.nodes_consolidated,
            current_hourly_cost_usd=round(hourly_cost, 4),
            baseline_hourly_cost_usd=round(base, 4),
            annualized_savings_usd=round(max(0.0, base - hourly_cost) * 8760.0, 2),
            reactive_sla_violation_minutes=reactive_state.sla_violation_minutes,
            proactive_sla_violation_minutes=proactive_state.sla_violation_minutes,
            reactive_idle_pod_minutes=reactive_state.idle_pod_minutes_total,
            proactive_idle_pod_minutes=proactive_state.idle_pod_minutes_total,
        )

        # ---- chart history ------------------------------------------------------------------
        pred_now = self.forecast_for_minute.get(step)
        chart_point = HistoryPoint(
                step=step,
                sim_time=now,
                actual_rps=round(point["rps"], 2),
                predicted_p50_rps_for_now=round(pred_now[0], 2) if pred_now else None,
                predicted_p90_rps_for_now=round(pred_now[1], 2) if pred_now else None,
                forecast_p90_t5=round(forecast["t_plus_5"]["rps"]["p90"], 2),
                forecast_p90_t10=round(forecast["t_plus_10"]["rps"]["p90"], 2),
                reactive_ready_pods=reactive_state.ready_pods,
                proactive_ready_pods=proactive_state.ready_pods,
                required_pods=int(math.ceil(point["rps"] / s.pod_capacity_rps)),
                queue_depth=round(point["queue_depth"], 1),
                memory_pressure_pct=round(point["memory_pressure_pct"], 2),
        )
        self.chart_history.append(chart_point)

        ev = self.simulator.active_event(self.simulator.minute - 1)
        return SimulationStepMetrics(
            step=step,
            sim_time=now,
            chart_point=chart_point,
            telemetry=TelemetryPoint(**{k: v for k, v in point.items() if k in TELEMETRY_FIELDS}),
            forecast=ForecastResponse(**forecast),
            decision=decision,
            reactive=reactive_state,
            proactive=proactive_state,
            nodes=node_states(snap, annotations, s.underutilization_pct),
            consolidation=plan,
            kpis=kpis,
            active_event=TrafficEventInfo(**ev.to_dict()) if ev else None,
            log=list(self.log)[-25:],
        )

    # ------------------------------------------------------------------------------------
    def inject(self, kind: str, magnitude: float | None, duration_minutes: int | None) -> TrafficEvent:
        with self.lock:
            ev = self.simulator.inject_event(kind, magnitude, duration_minutes)
            self.last_injected = ev
            label = f"{ev.magnitude:.1f}x flash surge" if kind == "flash_surge" else f"{ev.magnitude * 100:.0f}% traffic drop"
            self._log(f"injected {label} (ramp {ev.ramp}m, hold {ev.hold}m, decay {ev.decay}m)")
            return ev

    def sim_time(self) -> datetime:
        with self.lock:
            return self.telemetry[-1]["timestamp"]

    def state(self) -> SimulationState:
        with self.lock:
            return SimulationState(current=self.current, history=list(self.chart_history))

    def consolidation_plan(self) -> ConsolidationPlan:
        with self.lock:
            return self.current.consolidation
