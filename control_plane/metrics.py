"""Prometheus metrics exported by the control plane at GET /metrics."""

from __future__ import annotations

from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram

from common.contracts import HORIZON_KEYS, QUANTILE_KEYS
from control_plane.schemas import ArmState, ConsolidationPlan, ScalingDecision


class ControlPlaneMetrics:
    def __init__(self, registry: CollectorRegistry = REGISTRY) -> None:
        self.forecast_rps = Gauge(
            "autoscaler_forecast_rps", "PatchTST RPS forecast", ["horizon", "quantile"], registry=registry
        )
        self.forecast_queue = Gauge(
            "autoscaler_forecast_queue_depth", "PatchTST queue-depth forecast", ["horizon", "quantile"], registry=registry
        )
        self.inference_latency = Histogram(
            "autoscaler_inference_latency_seconds",
            "Forecaster inference latency",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=registry,
        )
        self.desired_replicas = Gauge("autoscaler_desired_replicas", "Desired replicas per arm", ["arm"], registry=registry)
        self.ready_pods = Gauge("autoscaler_ready_pods", "Ready pods per arm", ["arm"], registry=registry)
        self.min_replicas = Gauge("autoscaler_min_replicas", "HPA minReplicas floor per arm", ["arm"], registry=registry)
        self.dropped = Gauge(
            "autoscaler_dropped_requests", "Cumulative dropped requests per arm (since reset)", ["arm"], registry=registry
        )
        self.idle_pod_minutes = Gauge(
            "autoscaler_idle_pod_minutes", "Cumulative idle pod-minutes per arm (since reset)", ["arm"], registry=registry
        )
        self.decisions = Counter(
            "autoscaler_scaling_decisions_total", "Proactive scaling decisions", ["action"], registry=registry
        )
        self.hourly_cost = Gauge("consolidator_hourly_cost_usd", "Current cluster cost ($/hr)", registry=registry)
        self.savings_hourly = Gauge(
            "consolidator_plan_savings_usd_per_hour", "Savings of the current consolidation plan ($/hr)", registry=registry
        )
        self.active_nodes = Gauge("consolidator_active_nodes", "Active (schedulable) nodes", registry=registry)
        self.nodes_consolidated = Gauge(
            "consolidator_nodes_consolidated", "Nodes drained since reset", registry=registry
        )

    def observe_forecast(self, forecast: dict) -> None:
        for hk in HORIZON_KEYS:
            for qk in QUANTILE_KEYS:
                self.forecast_rps.labels(horizon=hk, quantile=qk).set(forecast[hk]["rps"][qk])
                self.forecast_queue.labels(horizon=hk, quantile=qk).set(forecast[hk]["queue_depth"][qk])
        self.inference_latency.observe(forecast["inference_latency_ms"] / 1000.0)

    def observe_arm(self, arm: ArmState) -> None:
        self.desired_replicas.labels(arm=arm.name).set(arm.desired_replicas)
        self.ready_pods.labels(arm=arm.name).set(arm.ready_pods)
        self.min_replicas.labels(arm=arm.name).set(arm.min_replicas)
        self.dropped.labels(arm=arm.name).set(arm.dropped_requests_total)
        self.idle_pod_minutes.labels(arm=arm.name).set(arm.idle_pod_minutes_total)

    def observe_decision(self, decision: ScalingDecision) -> None:
        self.decisions.labels(action=decision.action).inc()

    def observe_plan(self, plan: ConsolidationPlan, hourly_cost: float, nodes_consolidated: int) -> None:
        self.hourly_cost.set(hourly_cost)
        self.savings_hourly.set(plan.hourly_savings_usd)
        self.active_nodes.set(plan.active_node_count)
        self.nodes_consolidated.set(nodes_consolidated)
