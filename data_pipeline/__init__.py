"""Telemetry generation: offline historical dataset + live streaming simulator."""

from data_pipeline.simulator import (  # noqa: F401
    SimulatorConfig,
    SimulatorMetrics,
    TelemetrySimulator,
    TrafficEvent,
    generate_historical,
    load_or_generate_historical,
)
