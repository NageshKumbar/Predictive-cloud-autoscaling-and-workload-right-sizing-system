"""Proactive autoscaler, reactive-HPA digital twin and Kubernetes actuator.

Production topology (DRY_RUN=false)
-----------------------------------
The predictive engine never fights the HPA. It patches ``spec.minReplicas`` of the target
HorizontalPodAutoscaler; the stock HPA keeps scaling *above* that floor on CPU. Forecast-driven
capacity is therefore a floor, and the reactive loop remains a safety net for anything the model
misses.

Digital twin (DRY_RUN=true)
---------------------------
Both arms run the same faithful re-implementation of the Kubernetes HPA algorithm
(15 s sync, 60 s metrics window, 10% tolerance, default scale-up policy "max(+100%, +4 pods) per 15 s",
300 s scale-down stabilisation) on identical traffic, with a 45 s container cold start:

  * reactive arm  : minReplicas = 2 (classic HPA)
  * proactive arm : minReplicas = output of ``ProactiveAutoscaler`` every simulated minute

Requests above ``ready_pods * 50 rps`` are dropped (cold-start overflow) and counted per arm, as
are idle pod-minutes (pods provisioned beyond what traffic needed).

Anti-flapping guardrails in ``ProactiveAutoscaler``
---------------------------------------------------
  * asymmetric quantiles: scale UP immediately to the P90 requirement, consider scale DOWN only
    when the P50 requirement (stabilised as the max over the last 300 s) is below the current floor;
  * a scale-down never goes below the highest P90 requirement of the last 300 s (otherwise the
    next noisy tick would scale straight back up — the classic flap);
  * 300 s cooldown after any change before a scale-down is allowed;
  * a single scale-down removes at most 50% of replicas;
  * hard clamp to [min_replicas=2, max_replicas=50].
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from common.contracts import POD_CAPACITY_RPS, POD_COLD_START_SECONDS
from control_plane.schemas import ArmState, ScalingDecision

logger = logging.getLogger("control_plane.scaler")


@dataclass
class ScalerConfig:
    pod_capacity_rps: float = POD_CAPACITY_RPS
    min_replicas: int = 2
    max_replicas: int = 50
    warmup_seconds: float = POD_COLD_START_SECONDS
    decision_interval_seconds: float = 60.0
    scale_down_cooldown_seconds: float = 300.0
    scale_down_stabilization_seconds: float = 300.0
    max_scale_down_fraction: float = 0.5
    queue_drain_seconds: float = 60.0
    queue_noise_floor: float = 50.0
    # HPA twin
    hpa_target_cpu_pct: float = 80.0
    hpa_sync_period_seconds: float = 15.0
    hpa_tolerance: float = 0.1
    hpa_metrics_window_seconds: float = 60.0
    hpa_cpu_cap_pct: float = 150.0  # CPU limit = 1.5x request: saturated pods cannot report more

    def clamp(self, n: int) -> int:
        return int(min(self.max_replicas, max(self.min_replicas, n)))


# --------------------------------------------------------------------------------------
# Proactive (forecast-driven) autoscaler
# --------------------------------------------------------------------------------------
class ProactiveAutoscaler:
    def __init__(self, config: ScalerConfig | None = None) -> None:
        self.config = config or ScalerConfig()
        self._p50_recommendations: deque[tuple[float, int]] = deque()
        self._p90_recommendations: deque[tuple[float, int]] = deque()
        self._last_change_s: float = -math.inf
        self._first_seen_s: float | None = None

    def reset(self) -> None:
        self._p50_recommendations.clear()
        self._p90_recommendations.clear()
        self._last_change_s = -math.inf
        self._first_seen_s = None

    def pods_for(self, rps: float) -> int:
        return int(math.ceil(max(rps, 0.0) / self.config.pod_capacity_rps))

    def _queue_pods(self, queue: float) -> int:
        c = self.config
        if queue <= c.queue_noise_floor:
            return 0
        return int(math.ceil(queue / (c.pod_capacity_rps * c.queue_drain_seconds)))

    def _lead_time_rps(self, current_rps: float, p90_t5: float, p90_t10: float) -> float:
        """P90 demand at the moment pods ordered *now* would have to cover until the next decision:
        t + warm-up (45 s) + decision interval (60 s), linearly interpolated on the forecast path."""
        c = self.config
        lead_min = (c.warmup_seconds + c.decision_interval_seconds) / 60.0
        if lead_min <= 5.0:
            return current_rps + (p90_t5 - current_rps) * (lead_min / 5.0)
        return p90_t5 + (p90_t10 - p90_t5) * min(1.0, (lead_min - 5.0) / 5.0)

    def decide(
        self,
        now: datetime,
        now_s: float,
        forecast: dict[str, Any],
        current_rps: float,
        current_replicas: int,
        dry_run: bool = True,
    ) -> ScalingDecision:
        c = self.config
        t5, t10 = forecast["t_plus_5"], forecast["t_plus_10"]
        p90_t5, p90_t10 = t5["rps"]["p90"], t10["rps"]["p90"]
        p90_rps = max(p90_t5, p90_t10)
        p50_rps = max(t5["rps"]["p50"], t10["rps"]["p50"])
        p90_queue = max(t5["queue_depth"]["p90"], t10["queue_depth"]["p90"])
        p50_queue = max(t5["queue_depth"]["p50"], t10["queue_depth"]["p50"])
        lead_rps = self._lead_time_rps(current_rps, p90_t5, p90_t10)

        queue_pods = self._queue_pods(p90_queue)
        required_p90 = self.pods_for(max(p90_rps, lead_rps, current_rps))
        required_p50 = self.pods_for(max(p50_rps, current_rps))
        up_target = c.clamp(required_p90 + queue_pods)
        p50_target = c.clamp(required_p50 + self._queue_pods(p50_queue))

        # Stabilisation windows (conservative scale-down signals).
        self._p50_recommendations.append((now_s, p50_target))
        self._p90_recommendations.append((now_s, up_target))
        for q in (self._p50_recommendations, self._p90_recommendations):
            while q and now_s - q[0][0] > c.scale_down_stabilization_seconds:
                q.popleft()
        stabilized_p50 = max(r for _, r in self._p50_recommendations)
        stabilized_p90 = max(r for _, r in self._p90_recommendations)

        if self._first_seen_s is None:
            self._first_seen_s = now_s
        # The stabilisation window must be fully observed before the first scale-down (cold start).
        warm = now_s - self._first_seen_s >= c.scale_down_stabilization_seconds
        cooldown_remaining = max(
            0.0,
            self._last_change_s + c.scale_down_cooldown_seconds - now_s,
            self._first_seen_s + c.scale_down_stabilization_seconds - now_s,
        )
        current = c.clamp(current_replicas)

        if up_target > current:
            action, desired = "scale_up", up_target
            reason = (
                f"P90 demand {p90_rps:.0f} rps (lead-time {lead_rps:.0f}) + queue P90 {p90_queue:.0f} "
                f"-> {required_p90}+{queue_pods} pods > current {current}; pre-warming {desired - current} pods "
                f"{c.warmup_seconds:.0f}s ahead of arrival"
            )
            self._last_change_s = now_s
        else:
            # P50 decides *whether* to scale down; the floor never undercuts any P90 requirement
            # seen in the stabilisation window, so the next tick cannot bounce straight back up.
            floor = max(stabilized_p50, stabilized_p90)
            if warm and stabilized_p50 < current and floor < current and cooldown_remaining <= 0.0:
                limited = int(math.ceil(current * (1.0 - c.max_scale_down_fraction)))
                desired = c.clamp(max(floor, limited))
                action = "scale_down" if desired < current else "hold"
                reason = (
                    f"P50 demand stabilised over {c.scale_down_stabilization_seconds:.0f}s needs {stabilized_p50} pods, "
                    f"5-min max P90 needs {stabilized_p90}; releasing {current - desired} pods"
                )
                if action == "scale_down":
                    self._last_change_s = now_s
            else:
                action, desired = "hold", current
                if floor < current:
                    reason = f"scale-down to {floor} deferred: cooldown {cooldown_remaining:.0f}s remaining"
                else:
                    reason = (
                        f"capacity matches forecast (P90 needs {up_target}, 5-min max P90 {stabilized_p90}, "
                        f"P50 needs {stabilized_p50})"
                    )

        return ScalingDecision(
            timestamp=now,
            action=action,
            current_replicas=current,
            desired_replicas=desired,
            reason=reason,
            predicted_rps_p50=round(p50_rps, 3),
            predicted_rps_p90=round(p90_rps, 3),
            predicted_queue_p90=round(p90_queue, 3),
            required_pods_p90=required_p90,
            required_pods_p50=required_p50,
            queue_drain_pods=queue_pods,
            current_rps=round(current_rps, 3),
            cooldown_remaining_s=round(max(
                0.0,
                self._last_change_s + c.scale_down_cooldown_seconds - now_s,
                self._first_seen_s + c.scale_down_stabilization_seconds - now_s,
            ), 1),
            dry_run=dry_run,
        )


# --------------------------------------------------------------------------------------
# Pod lifecycle with cold starts
# --------------------------------------------------------------------------------------
class PodPool:
    def __init__(self, initial_ready: int, warmup_seconds: float) -> None:
        self.ready = int(initial_ready)
        self.booting: list[float] = []  # ready_at timestamps (sim seconds)
        self.warmup_seconds = warmup_seconds

    @property
    def total(self) -> int:
        return self.ready + len(self.booting)

    def advance(self, now_s: float) -> int:
        done = [t for t in self.booting if t <= now_s + 1e-9]
        if done:
            self.booting = [t for t in self.booting if t > now_s + 1e-9]
            self.ready += len(done)
        return len(done)

    def scale_to(self, n: int, now_s: float) -> None:
        n = max(0, int(n))
        if n > self.total:
            self.booting.extend([now_s + self.warmup_seconds] * (n - self.total))
        elif n < self.total:
            remove = self.total - n
            # Kubernetes deletes not-ready pods first.
            self.booting.sort()
            while remove > 0 and self.booting:
                self.booting.pop()
                remove -= 1
            self.ready = max(0, self.ready - remove)


# --------------------------------------------------------------------------------------
# Kubernetes HPA digital twin
# --------------------------------------------------------------------------------------
class HPATwin:
    """Discrete-time re-implementation of the autoscaling/v2 HPA controller for one Deployment."""

    def __init__(self, name: str, config: ScalerConfig, initial_replicas: int, min_replicas: int | None = None) -> None:
        self.name = name
        self.config = config
        self.min_replicas = config.clamp(min_replicas if min_replicas is not None else config.min_replicas)
        self.desired = config.clamp(max(initial_replicas, self.min_replicas))
        self.pool = PodPool(self.desired, config.warmup_seconds)
        self._cpu_samples: deque[tuple[float, float]] = deque()
        self._recommendations: deque[tuple[float, int]] = deque()
        self._last_sync_s = -math.inf
        self.last_cpu_pct = 0.0
        # accounting
        self.dropped_total = 0.0
        self.dropped_step = 0.0
        self.idle_pod_minutes = 0.0
        self.pod_minutes = 0.0
        self.sla_violation_minutes = 0
        self.scale_events = 0
        self._dropped_this_minute = 0.0

    def set_min_replicas(self, n: int) -> None:
        """Equivalent of patching HPA spec.minReplicas (takes effect at the next 15 s sync)."""
        self.min_replicas = self.config.clamp(n)

    def capacity_rps(self) -> float:
        return self.pool.ready * self.config.pod_capacity_rps

    def tick(self, now_s: float, rps: float, dt: float) -> None:
        c = self.config
        self.pool.advance(now_s)
        ready = self.pool.ready
        capacity = ready * c.pod_capacity_rps
        cpu = c.hpa_cpu_cap_pct if ready == 0 else min(c.hpa_cpu_cap_pct, rps / capacity * 100.0)
        self.last_cpu_pct = cpu
        self._cpu_samples.append((now_s, cpu))
        while self._cpu_samples and now_s - self._cpu_samples[0][0] > c.hpa_metrics_window_seconds:
            self._cpu_samples.popleft()

        dropped = max(0.0, rps - capacity) * dt
        self.dropped_total += dropped
        self.dropped_step += dropped
        self._dropped_this_minute += dropped
        needed = math.ceil(rps / c.pod_capacity_rps)
        self.idle_pod_minutes += max(0, self.pool.total - needed) * dt / 60.0
        self.pod_minutes += self.pool.total * dt / 60.0

        if now_s - self._last_sync_s >= c.hpa_sync_period_seconds - 1e-9:
            self._sync(now_s)

    def close_minute(self) -> None:
        if self._dropped_this_minute > 0.5:
            self.sla_violation_minutes += 1
        self._dropped_this_minute = 0.0

    def _sync(self, now_s: float) -> None:
        c = self.config
        self._last_sync_s = now_s
        cpu_avg = sum(v for _, v in self._cpu_samples) / max(len(self._cpu_samples), 1)
        ready = max(self.pool.ready, 1)
        ratio = cpu_avg / c.hpa_target_cpu_pct
        if abs(ratio - 1.0) <= c.hpa_tolerance:
            recommendation = self.desired
        else:
            recommendation = int(math.ceil(ready * ratio))
        recommendation = c.clamp(max(recommendation, self.min_replicas))

        # Scale-down stabilisation: use the highest recommendation of the last 300 s.
        self._recommendations.append((now_s, recommendation))
        while self._recommendations and now_s - self._recommendations[0][0] > c.scale_down_stabilization_seconds:
            self._recommendations.popleft()
        if recommendation < self.desired:
            new = max(r for _, r in self._recommendations)
            new = min(new, self.desired)
        else:
            new = recommendation
        # Default scale-up policy: max(100% increase, +4 pods) per period.
        if new > self.desired:
            new = min(new, max(self.desired * 2, self.desired + 4))
        new = c.clamp(max(new, self.min_replicas))
        if new != self.desired:
            self.scale_events += 1
            self.desired = new
        if self.pool.total != self.desired:
            self.pool.scale_to(self.desired, now_s)

    def state(self) -> ArmState:
        return ArmState(
            name=self.name,  # type: ignore[arg-type]
            desired_replicas=self.desired,
            ready_pods=self.pool.ready,
            booting_pods=len(self.pool.booting),
            min_replicas=self.min_replicas,
            capacity_rps=self.capacity_rps(),
            cpu_utilization_pct=round(self.last_cpu_pct, 2),
            dropped_requests_step=round(self.dropped_step, 2),
            dropped_requests_total=round(self.dropped_total, 2),
            idle_pod_minutes_total=round(self.idle_pod_minutes, 2),
            pod_minutes_total=round(self.pod_minutes, 2),
            sla_violation_minutes=self.sla_violation_minutes,
            scale_events=self.scale_events,
        )


# --------------------------------------------------------------------------------------
# Kubernetes actuator
# --------------------------------------------------------------------------------------
class KubernetesActuator:
    """Patches ``spec.minReplicas`` of the target HPA (DRY_RUN=false) or logs the intent (DRY_RUN=true)."""

    def __init__(self, dry_run: bool, namespace: str, hpa_name: str) -> None:
        self.dry_run = dry_run
        self.namespace = namespace
        self.hpa_name = hpa_name
        self.history: deque[dict[str, Any]] = deque(maxlen=200)

    def _api(self) -> Any:
        from control_plane.k8s import load_kube_config

        client = load_kube_config()
        return client.AutoscalingV2Api()

    def read_hpa(self) -> dict[str, Any]:
        if self.dry_run:
            return {}
        hpa = self._api().read_namespaced_horizontal_pod_autoscaler(self.hpa_name, self.namespace)
        status = hpa.status
        return {
            "min_replicas": hpa.spec.min_replicas or 1,
            "max_replicas": hpa.spec.max_replicas,
            "current_replicas": (status.current_replicas if status else None) or 0,
            "desired_replicas": (status.desired_replicas if status else None) or 0,
        }

    def apply_min_replicas(self, replicas: int) -> tuple[bool, str | None]:
        """Returns (actuated, error)."""
        entry: dict[str, Any] = {"hpa": f"{self.namespace}/{self.hpa_name}", "min_replicas": replicas}
        if self.dry_run:
            entry["mode"] = "dry_run"
            self.history.append(entry)
            logger.debug("DRY_RUN: would patch HPA %s minReplicas=%d", entry["hpa"], replicas)
            return False, None
        try:
            api = self._api()
            hpa = api.read_namespaced_horizontal_pod_autoscaler(self.hpa_name, self.namespace)
            target = min(int(replicas), int(hpa.spec.max_replicas))
            if hpa.spec.min_replicas == target:
                entry.update(mode="live", result="unchanged")
                self.history.append(entry)
                return False, None
            api.patch_namespaced_horizontal_pod_autoscaler(
                self.hpa_name, self.namespace, {"spec": {"minReplicas": target}}
            )
            entry.update(mode="live", result="patched", applied=target)
            self.history.append(entry)
            logger.info("patched HPA %s minReplicas=%d", entry["hpa"], target)
            return True, None
        except Exception as exc:  # actuator failures must not stop the control loop
            entry.update(mode="live", result="error", error=str(exc))
            self.history.append(entry)
            logger.exception("failed to patch HPA %s", entry["hpa"])
            return False, str(exc)
