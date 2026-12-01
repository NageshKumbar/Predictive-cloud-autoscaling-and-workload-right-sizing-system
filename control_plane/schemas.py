"""Strict Pydantic v2 API contracts for the control plane.

Every model forbids unknown fields (``extra="forbid"``) so contract drift between the dashboard,
the simulator and the ML engine fails loudly instead of silently.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from common.contracts import SEQ_LEN, temporal_encodings


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------------------
# Telemetry & forecasting
# --------------------------------------------------------------------------------------
class TelemetryPoint(StrictModel):
    timestamp: datetime
    rps: float = Field(ge=0.0, description="incoming requests per second (1-minute average)")
    memory_pressure_pct: float = Field(ge=0.0, le=100.0)
    queue_depth: float = Field(ge=0.0, description="queued / backlogged requests")
    hour_sin: float | None = Field(default=None, ge=-1.0, le=1.0)
    hour_cos: float | None = Field(default=None, ge=-1.0, le=1.0)
    dow_sin: float | None = Field(default=None, ge=-1.0, le=1.0)
    dow_cos: float | None = Field(default=None, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def _fill_calendar(self) -> "TelemetryPoint":
        if None in (self.hour_sin, self.hour_cos, self.dow_sin, self.dow_cos):
            enc = temporal_encodings(self.timestamp)
            self.hour_sin, self.hour_cos = enc["hour_sin"], enc["hour_cos"]
            self.dow_sin, self.dow_cos = enc["dow_sin"], enc["dow_cos"]
        return self


class ForecastRequest(StrictModel):
    window: list[TelemetryPoint] = Field(
        min_length=1,
        max_length=1440,
        description=f"most recent telemetry, oldest first; the last {SEQ_LEN} points are used "
        "(shorter windows are left-padded)",
    )


class QuantileForecast(StrictModel):
    p50: float
    p90: float


class HorizonForecast(StrictModel):
    rps: QuantileForecast
    memory_pressure_pct: QuantileForecast
    queue_depth: QuantileForecast


class ForecastResponse(StrictModel):
    t_plus_5: HorizonForecast
    t_plus_10: HorizonForecast
    inference_latency_ms: float = Field(ge=0.0)
    model_source: Literal["patchtst", "heuristic_fallback"]
    model_trained_at: str | None = None


# --------------------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------------------
class ScalingDecision(StrictModel):
    timestamp: datetime
    action: Literal["scale_up", "scale_down", "hold"]
    current_replicas: int = Field(ge=0)
    desired_replicas: int = Field(ge=0)
    reason: str
    predicted_rps_p50: float
    predicted_rps_p90: float
    predicted_queue_p90: float
    required_pods_p90: int
    required_pods_p50: int
    queue_drain_pods: int
    current_rps: float
    cooldown_remaining_s: float = Field(ge=0.0)
    dry_run: bool
    actuated: bool = False
    actuation_error: str | None = None


class ArmState(StrictModel):
    """One arm of the A/B digital twin (reactive HPA vs. proactive predictive scaler)."""

    name: Literal["reactive", "proactive"]
    desired_replicas: int
    ready_pods: int
    booting_pods: int
    min_replicas: int
    capacity_rps: float
    cpu_utilization_pct: float
    dropped_requests_step: float
    dropped_requests_total: float
    idle_pod_minutes_total: float
    pod_minutes_total: float
    sla_violation_minutes: int
    scale_events: int


# --------------------------------------------------------------------------------------
# Cluster & consolidation
# --------------------------------------------------------------------------------------
NodeStatus = Literal["active", "cordoned", "draining", "terminated"]


class NodeState(StrictModel):
    name: str
    instance_type: str
    pool: Literal["cpu", "gpu"]
    hourly_cost_usd: float
    status: NodeStatus
    cpu_allocatable_m: float
    mem_allocatable_mi: float
    gpu_allocatable: int
    cpu_requested_m: float
    mem_requested_mi: float
    gpu_requested: int
    cpu_util_pct: float
    mem_util_pct: float
    cpu_util_15m_pct: float
    mem_util_15m_pct: float
    pod_count: int
    underutilized: bool
    plan_action: Literal["keep", "drain", "blocked", "target", "removed"] = "keep"
    plan_note: str = ""


class PodMove(StrictModel):
    pod: str
    namespace: str
    app: str
    from_node: str
    to_node: str
    cpu_request_m: float
    mem_request_mi: float


class DrainAction(StrictModel):
    node: str
    instance_type: str
    hourly_cost_usd: float
    cpu_util_15m_pct: float
    mem_util_15m_pct: float
    pod_moves: list[PodMove]
    reason: str


class BlockedNode(StrictModel):
    node: str
    reason: str


class ConsolidationPlan(StrictModel):
    generated_at: datetime
    nodes_to_drain: list[DrainAction]
    blocked: list[BlockedNode]
    candidate_count: int
    active_node_count: int
    current_hourly_cost_usd: float
    projected_hourly_cost_usd: float
    hourly_savings_usd: float
    annual_savings_usd: float
    savings_pct: float
    utilization_ceiling_pct: float
    underutilization_threshold_pct: float
    window_minutes: int
    forecast_reserved_pods: int = 0
    executed: bool = False
    dry_run: bool = True


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------
class KPISet(StrictModel):
    dropped_requests_prevented: float
    reactive_dropped_requests: float
    proactive_dropped_requests: float
    cost_savings_pct: float
    node_cost_savings_pct: float
    pod_minutes_saved_pct: float
    inference_latency_ms: float
    nodes_consolidated: int
    current_hourly_cost_usd: float
    baseline_hourly_cost_usd: float
    annualized_savings_usd: float
    reactive_sla_violation_minutes: int
    proactive_sla_violation_minutes: int
    reactive_idle_pod_minutes: float
    proactive_idle_pod_minutes: float


class TrafficEventInfo(StrictModel):
    kind: Literal["flash_surge", "overnight_drop"]
    start_minute: int
    end_minute: int
    magnitude: float
    ramp: int
    hold: int
    decay: int
    source: str


class SimulationStepMetrics(StrictModel):
    step: int
    sim_time: datetime
    chart_point: "HistoryPoint"
    telemetry: TelemetryPoint
    forecast: ForecastResponse
    decision: ScalingDecision
    reactive: ArmState
    proactive: ArmState
    nodes: list[NodeState]
    consolidation: ConsolidationPlan
    kpis: KPISet
    active_event: TrafficEventInfo | None = None
    log: list[str] = Field(default_factory=list)


class HistoryPoint(StrictModel):
    step: int
    sim_time: datetime
    actual_rps: float
    predicted_p90_rps_for_now: float | None
    predicted_p50_rps_for_now: float | None
    forecast_p90_t5: float
    forecast_p90_t10: float
    reactive_ready_pods: int
    proactive_ready_pods: int
    required_pods: int
    queue_depth: float
    memory_pressure_pct: float


SimulationStepMetrics.model_rebuild()


class SimulationState(StrictModel):
    current: SimulationStepMetrics
    history: list[HistoryPoint]


class SpikeRequest(StrictModel):
    kind: Literal["flash_surge", "overnight_drop"] = "flash_surge"
    magnitude: float | None = Field(
        default=None,
        gt=0.0,
        le=10.0,
        description="flash_surge: traffic multiplier (default 5.0). overnight_drop: fraction removed (default 0.8)",
    )
    duration_minutes: int | None = Field(default=None, ge=1, le=240, description="hold duration")


class SpikeResponse(StrictModel):
    injected: TrafficEventInfo
    sim_time: datetime
    message: str


class StepRequest(StrictModel):
    steps: int = Field(default=1, ge=1, le=240)


class TrainRequest(StrictModel):
    epochs: int = Field(default=25, ge=1, le=200)
    regenerate: bool = False


class TrainStatus(StrictModel):
    state: Literal["idle", "running", "completed", "failed"]
    epoch: int = 0
    epochs: int = 0
    last_val_loss: float | None = None
    last_val_rps_mae: float | None = None
    best_epoch: int | None = None
    message: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None


class HealthResponse(StrictModel):
    status: Literal["ok", "degraded"]
    dry_run: bool
    model_source: Literal["patchtst", "heuristic_fallback"]
    model_trained_at: str | None
    simulation_step: int
    sim_time: datetime
    uptime_s: float
    live_loop_enabled: bool
    version: str
