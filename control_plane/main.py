"""FastAPI control plane.

    uvicorn control_plane.main:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /                          dashboard (dashboard/index.html)
    GET  /health                    liveness/readiness + model & mode info
    GET  /config                    effective (non-secret) configuration
    POST /forecast                  PatchTST forecast for a telemetry window
    POST /simulation/step?steps=1   advance the digital twin by N simulated minutes, return full state
    POST /simulation/inject-spike   start a 5x flash surge or an overnight drop right now
    POST /simulation/reset          restart the digital twin
    GET  /simulation/state          current state + chart history (no advance)
    GET  /consolidation-plan        latest FFD consolidation plan (live plan when DRY_RUN=false)
    GET  /nodes                     node table of the simulated cluster
    POST /model/train               retrain in the background and hot-reload the model
    GET  /model/status              model + training status
    GET  /live/status               last live control-loop iteration (DRY_RUN=false)
    GET  /metrics                   Prometheus exposition
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

from common.contracts import DASHBOARD_PATH
from control_plane.config import settings
from control_plane.engine import SimulationEngine
from control_plane.metrics import ControlPlaneMetrics
from control_plane.schemas import (
    ConsolidationPlan,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    NodeState,
    SimulationState,
    SimulationStepMetrics,
    SpikeRequest,
    SpikeResponse,
    TrafficEventInfo,
    TrainRequest,
    TrainStatus,
)
from control_plane.training import TrainingManager
from data_pipeline.simulator import SimulatorMetrics
from ml_engine.inference import TrafficForecaster

VERSION = "1.0.0"

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("control_plane.main")

# Prometheus collectors are process-global: create them exactly once.
CP_METRICS = ControlPlaneMetrics(REGISTRY)
SIM_METRICS = SimulatorMetrics(REGISTRY)


class Runtime:
    forecaster: TrafficForecaster
    engine: SimulationEngine
    trainer: TrainingManager
    live: Any = None
    started_at: float = 0.0


runtime = Runtime()


async def _auto_step(interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(runtime.engine.step, 1)
        except Exception:
            logger.exception("auto-step failed")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    runtime.started_at = time.time()
    runtime.forecaster = TrafficForecaster(num_threads=settings.torch_threads)
    runtime.engine = SimulationEngine(settings, runtime.forecaster, CP_METRICS, SIM_METRICS)
    runtime.trainer = TrainingManager(runtime.forecaster)
    tasks: list[asyncio.Task] = []

    if settings.auto_train_on_startup and not runtime.forecaster.is_trained:
        logger.info("no trained checkpoint: starting background training (%d epochs)", settings.auto_train_epochs)
        runtime.trainer.start(settings.auto_train_epochs)
    if settings.sim_auto_step_seconds > 0:
        tasks.append(asyncio.create_task(_auto_step(settings.sim_auto_step_seconds)))
    if not settings.dry_run and settings.live_loop_enabled:
        from control_plane.live import LiveController

        runtime.live = LiveController(settings, runtime.forecaster, CP_METRICS)
        tasks.append(asyncio.create_task(runtime.live.loop()))
    logger.info(
        "control plane ready: DRY_RUN=%s model=%s live_loop=%s",
        settings.dry_run, runtime.forecaster.model_source, runtime.live is not None,
    )
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
            with suppress(asyncio.CancelledError):
                await t


app = FastAPI(
    title="Predictive Cloud Autoscaling & Workload Right-Sizing",
    version=VERSION,
    description="PatchTST-driven proactive autoscaler, reactive-HPA digital twin and FFD node consolidator.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    if not DASHBOARD_PATH.exists():
        raise HTTPException(status_code=404, detail="dashboard/index.html not found")
    return FileResponse(DASHBOARD_PATH, media_type="text/html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    f = runtime.forecaster
    live_ok = runtime.live is None or runtime.live.status.get("state") != "error"
    return HealthResponse(
        status="ok" if live_ok else "degraded",
        dry_run=settings.dry_run,
        model_source=f.model_source,  # type: ignore[arg-type]
        model_trained_at=f.trained_at,
        simulation_step=runtime.engine.step_count,
        sim_time=runtime.engine.sim_time(),
        uptime_s=round(time.time() - runtime.started_at, 1),
        live_loop_enabled=runtime.live is not None,
        version=VERSION,
    )


@app.get("/config")
def config() -> dict[str, Any]:
    s = settings
    return {
        "dry_run": s.dry_run,
        "target": {"namespace": s.target_namespace, "deployment": s.target_deployment, "hpa": s.target_hpa},
        "scaling": {
            "pod_capacity_rps": s.pod_capacity_rps,
            "min_replicas": s.min_replicas,
            "max_replicas": s.max_replicas,
            "pod_warmup_seconds": s.pod_warmup_seconds,
            "scale_down_cooldown_seconds": s.scale_down_cooldown_seconds,
            "hpa_target_cpu_pct": s.hpa_target_cpu_pct,
            "scale_up_quantile": "p90",
            "scale_down_quantile": "p50",
        },
        "consolidation": {
            "utilization_ceiling_pct": s.utilization_ceiling_pct,
            "underutilization_pct": s.underutilization_pct,
            "window_minutes": s.consolidation_window_minutes,
            "interval_minutes": s.consolidation_interval_minutes,
            "auto_consolidate": s.auto_consolidate,
            "enable_node_drain": s.enable_node_drain,
            "node_prices": s.node_prices,
        },
        "live": {
            "enabled": runtime.live is not None,
            "interval_seconds": s.live_loop_interval_seconds,
            "prometheus_url": s.prometheus_url,
        },
    }


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest) -> ForecastResponse:
    window = [p.model_dump() for p in req.window]
    result = runtime.forecaster.predict(window)
    CP_METRICS.observe_forecast(result)
    return ForecastResponse(**result)


@app.post("/simulation/step", response_model=SimulationStepMetrics)
def simulation_step(steps: int = Query(default=1, ge=1, le=240)) -> SimulationStepMetrics:
    return runtime.engine.step(steps)


@app.post("/simulation/inject-spike", response_model=SpikeResponse)
def inject_spike(req: SpikeRequest | None = None) -> SpikeResponse:
    req = req or SpikeRequest()
    ev = runtime.engine.inject(req.kind, req.magnitude, req.duration_minutes)
    if req.kind == "flash_surge":
        msg = f"{ev.magnitude:.1f}x flash surge starts now (ramp {ev.ramp} min, hold {ev.hold} min)"
    else:
        msg = f"traffic drops by {ev.magnitude * 100:.0f}% starting now (hold {ev.hold} min)"
    return SpikeResponse(injected=TrafficEventInfo(**ev.to_dict()), sim_time=runtime.engine.sim_time(), message=msg)


@app.post("/simulation/reset", response_model=SimulationStepMetrics)
def simulation_reset() -> SimulationStepMetrics:
    return runtime.engine.reset()


@app.get("/simulation/state", response_model=SimulationState)
def simulation_state() -> SimulationState:
    return runtime.engine.state()


@app.get("/consolidation-plan", response_model=ConsolidationPlan)
def consolidation_plan() -> ConsolidationPlan:
    if runtime.live is not None and "consolidation" in runtime.live.status:
        return ConsolidationPlan(**runtime.live.status["consolidation"])
    return runtime.engine.consolidation_plan()


@app.get("/nodes", response_model=list[NodeState])
def nodes() -> list[NodeState]:
    return runtime.engine.current.nodes


@app.post("/model/train", response_model=TrainStatus, status_code=status.HTTP_202_ACCEPTED)
def model_train(req: TrainRequest | None = None) -> TrainStatus:
    req = req or TrainRequest()
    return runtime.trainer.start(req.epochs, req.regenerate)


@app.get("/model/status")
def model_status() -> dict[str, Any]:
    return {"forecaster": runtime.forecaster.status(), "training": runtime.trainer.status().model_dump(mode="json")}


@app.get("/live/status")
def live_status() -> dict[str, Any]:
    if runtime.live is None:
        return {"enabled": False, "reason": "DRY_RUN=true or LIVE_LOOP_ENABLED=false"}
    return {"enabled": True, **runtime.live.status}


@app.get("/metrics", include_in_schema=False)
def metrics(_: Request) -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
