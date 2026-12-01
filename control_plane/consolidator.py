"""Right-sizing consolidator: First-Fit-Decreasing bin-packing with PDB-aware safe node draining.

Algorithm (``BinPackingConsolidator.plan``)
  1. Candidates = active nodes whose 15-minute rolling average CPU *and* memory utilisation are
     both < 30% (nodes without a full 15-minute history are never candidates).
     Ordered emptiest first, most expensive first on ties.
  2. For every candidate (in order), simulate draining it:
       * DaemonSet pods are ignored (they die with the node);
       * any non-evictable pod (bare pod / local storage) blocks the drain;
       * PodDisruptionBudgets: the evictions this plan already spent plus this node's evictions
         must stay within each PDB's ``disruptionsAllowed``;
       * pods are sorted by size (decreasing) and placed First-Fit onto the remaining active nodes
         sorted fullest-first; a placement is valid only if requests fit allocatable and the target
         stays <= 75% for CPU and memory, by requests *and* by 15-minute observed usage;
       * GPU pods need a free GPU; CPU pods may not land on GPU nodes (nvidia.com/gpu taint).
     If every pod fits, the drain is committed to the simulated state; otherwise the node is
     reported as blocked with the exact reason.
  3. Forecast-aware headroom (extra feature): if the PatchTST P90 predicts N more replicas of the
     autoscaled workload within 10 minutes, N phantom pods must still fit after the drains;
     drains are rolled back (last first) until they do. Consolidation never fights an imminent surge.
  4. Report nodes to cordon/drain, every pod move, blocked nodes and the cost delta
     ($/hr, annualised $, % reduction).

``ClusterSimulator`` provides a realistic multi-node cluster for DRY_RUN=true (c6i.xlarge CPU nodes
at $0.17/hr, g5.xlarge GPU nodes at $1.006/hr, system DaemonSets, stateful services with strict PDBs,
GPU inference, a bare pod...). ``LiveClusterAdapter`` builds the same snapshot from a real cluster
and executes plans with cordon + Eviction API calls (DRY_RUN=false).
"""

from __future__ import annotations

import copy
import logging
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from control_plane.schemas import BlockedNode, ConsolidationPlan, DrainAction, NodeState, PodMove

logger = logging.getLogger("control_plane.consolidator")

HOURS_PER_YEAR = 8760.0

# Allocatable after kubelet/system reservations (approximate EKS values).
INSTANCE_TYPES: dict[str, dict[str, Any]] = {
    "c6i.xlarge": {"cpu_m": 3920.0, "mem_mi": 6650.0, "gpu": 0, "pool": "cpu", "price": 0.17},
    "g5.xlarge": {"cpu_m": 3920.0, "mem_mi": 14900.0, "gpu": 1, "pool": "gpu", "price": 1.006},
}


# --------------------------------------------------------------------------------------
# Cluster model
# --------------------------------------------------------------------------------------
@dataclass
class Pod:
    name: str
    namespace: str
    app: str
    node: str
    cpu_request_m: float
    mem_request_mi: float
    gpu: int = 0
    cpu_usage_m: float = 0.0
    mem_usage_mi: float = 0.0
    daemonset: bool = False
    evictable: bool = True
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class Node:
    name: str
    instance_type: str
    pool: str
    hourly_cost: float
    cpu_alloc_m: float
    mem_alloc_mi: float
    gpu_alloc: int
    status: str = "active"  # active | cordoned | draining | terminated
    provisioned_by: str = "baseline"
    window: int = 15
    cpu_hist: deque = field(default_factory=deque)
    mem_hist: deque = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.cpu_hist = deque(self.cpu_hist, maxlen=self.window)
        self.mem_hist = deque(self.mem_hist, maxlen=self.window)

    def avg_cpu_pct(self) -> float:
        return float(np.mean(self.cpu_hist)) if self.cpu_hist else 0.0

    def avg_mem_pct(self) -> float:
        return float(np.mean(self.mem_hist)) if self.mem_hist else 0.0

    def history_full(self) -> bool:
        return len(self.cpu_hist) >= self.window


@dataclass
class PDB:
    name: str
    namespace: str
    selector: dict[str, str]
    min_available: int | None = None
    max_unavailable: int | str | None = None
    disruptions_allowed: int | None = None  # authoritative when read from a live cluster

    def matches(self, pod: Pod) -> bool:
        return pod.namespace == self.namespace and all(pod.labels.get(k) == v for k, v in self.selector.items())

    def allowed(self, pods: Iterable[Pod]) -> int:
        if self.disruptions_allowed is not None:
            return max(0, int(self.disruptions_allowed))
        healthy = sum(1 for p in pods if self.matches(p))
        if self.min_available is not None:
            return max(0, healthy - int(self.min_available))
        if self.max_unavailable is not None:
            mu = self.max_unavailable
            if isinstance(mu, str) and mu.endswith("%"):
                return int(math.ceil(healthy * float(mu[:-1]) / 100.0))
            return max(0, int(mu))
        return healthy


@dataclass
class ClusterSnapshot:
    nodes: dict[str, Node]
    pods: list[Pod]
    pdbs: list[PDB]

    def pods_on(self, node: str) -> list[Pod]:
        return [p for p in self.pods if p.node == node]

    def active_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.status == "active"]

    def hourly_cost(self) -> float:
        return sum(n.hourly_cost for n in self.nodes.values() if n.status != "terminated")


# --------------------------------------------------------------------------------------
# Bin-packing consolidator
# --------------------------------------------------------------------------------------
@dataclass
class _Bin:
    node: Node
    cpu_req: float
    mem_req: float
    gpu_req: int
    cpu_use: float  # 15-min average observed usage (millicores)
    mem_use: float

    def fits(self, pod: Pod, ceiling: float) -> bool:
        n = self.node
        if pod.gpu > 0:
            if n.gpu_alloc - self.gpu_req < pod.gpu:
                return False
        elif n.pool == "gpu":
            return False  # GPU nodes are tainted for GPU workloads only
        cpu_req = self.cpu_req + pod.cpu_request_m
        mem_req = self.mem_req + pod.mem_request_mi
        if cpu_req > n.cpu_alloc_m or mem_req > n.mem_alloc_mi:
            return False
        lim_cpu = n.cpu_alloc_m * ceiling / 100.0
        lim_mem = n.mem_alloc_mi * ceiling / 100.0
        if cpu_req > lim_cpu or mem_req > lim_mem:
            return False
        if self.cpu_use + pod.cpu_usage_m > lim_cpu or self.mem_use + pod.mem_usage_mi > lim_mem:
            return False
        return True

    def add(self, pod: Pod) -> None:
        self.cpu_req += pod.cpu_request_m
        self.mem_req += pod.mem_request_mi
        self.gpu_req += pod.gpu
        self.cpu_use += pod.cpu_usage_m
        self.mem_use += pod.mem_usage_mi

    def fill_ratio(self) -> float:
        return max(self.cpu_req / self.node.cpu_alloc_m, self.mem_req / self.node.mem_alloc_mi)


class BinPackingConsolidator:
    def __init__(
        self,
        utilization_ceiling_pct: float = 75.0,
        underutilization_pct: float = 30.0,
        window_minutes: int = 15,
    ) -> None:
        self.ceiling = utilization_ceiling_pct
        self.under = underutilization_pct
        self.window = window_minutes

    def _make_bins(self, snap: ClusterSnapshot) -> dict[str, _Bin]:
        bins: dict[str, _Bin] = {}
        for n in snap.active_nodes():
            pods = snap.pods_on(n.name)
            bins[n.name] = _Bin(
                node=n,
                cpu_req=sum(p.cpu_request_m for p in pods),
                mem_req=sum(p.mem_request_mi for p in pods),
                gpu_req=sum(p.gpu for p in pods),
                # 15-minute observed usage is what the "stay below 75%" rule protects.
                cpu_use=max(n.avg_cpu_pct() / 100.0 * n.cpu_alloc_m, sum(p.cpu_usage_m for p in pods)),
                mem_use=max(n.avg_mem_pct() / 100.0 * n.mem_alloc_mi, sum(p.mem_usage_mi for p in pods)),
            )
        return bins

    def plan(
        self,
        snap: ClusterSnapshot,
        now: datetime,
        reserve_pod: Pod | None = None,
        reserve_count: int = 0,
        dry_run: bool = True,
    ) -> tuple[ConsolidationPlan, dict[str, tuple[str, str]]]:
        annotations: dict[str, tuple[str, str]] = {}
        bins = self._make_bins(snap)
        pdb_budget = {id(pdb): pdb.allowed(snap.pods) for pdb in snap.pdbs}

        candidates = [
            n for n in snap.active_nodes()
            if n.history_full() and n.avg_cpu_pct() < self.under and n.avg_mem_pct() < self.under
        ]
        candidates.sort(key=lambda n: (n.avg_cpu_pct() + n.avg_mem_pct(), -n.hourly_cost, n.name))

        drained: list[tuple[Node, list[PodMove], dict[int, int], dict[str, _Bin]]] = []
        blocked: list[BlockedNode] = []
        targets: set[str] = set()
        drained_names: set[str] = set()

        for cand in candidates:
            if cand.name in targets:
                annotations[cand.name] = ("target", "receives pods from a drained node")
                continue
            movable = [p for p in snap.pods_on(cand.name) if not p.daemonset]
            # (a) evictability
            stuck = [p for p in movable if not p.evictable]
            if stuck:
                reason = f"pod {stuck[0].namespace}/{stuck[0].name} is not evictable (no controller / local storage)"
                blocked.append(BlockedNode(node=cand.name, reason=reason))
                annotations[cand.name] = ("blocked", reason)
                continue
            # (b) PodDisruptionBudgets
            need: dict[int, int] = {}
            pdb_reason = None
            for p in movable:
                for pdb in snap.pdbs:
                    if pdb.matches(p):
                        need[id(pdb)] = need.get(id(pdb), 0) + 1
            for pdb in snap.pdbs:
                k = id(pdb)
                if need.get(k, 0) > pdb_budget[k]:
                    pdb_reason = (
                        f"PDB {pdb.namespace}/{pdb.name} allows {pdb_budget[k]} more disruption(s), "
                        f"drain needs {need[k]}"
                    )
                    break
            if pdb_reason:
                blocked.append(BlockedNode(node=cand.name, reason=pdb_reason))
                annotations[cand.name] = ("blocked", pdb_reason)
                continue
            # (c) First-Fit-Decreasing placement under the utilisation ceiling
            trial = {k: copy.copy(b) for k, b in bins.items() if k != cand.name and k not in drained_names}
            order = sorted(trial.values(), key=lambda b: (-b.fill_ratio(), b.node.name))
            pods_sorted = sorted(
                movable,
                key=lambda p: (p.gpu, p.cpu_request_m / cand.cpu_alloc_m + p.mem_request_mi / cand.mem_alloc_mi),
                reverse=True,
            )
            moves: list[PodMove] = []
            failed: Pod | None = None
            for p in pods_sorted:
                dest = next((b for b in order if b.fits(p, self.ceiling)), None)
                if dest is None:
                    failed = p
                    break
                dest.add(p)
                moves.append(
                    PodMove(
                        pod=p.name, namespace=p.namespace, app=p.app, from_node=cand.name,
                        to_node=dest.node.name, cpu_request_m=p.cpu_request_m, mem_request_mi=p.mem_request_mi,
                    )
                )
            if failed is not None:
                why = "no node with a free GPU" if failed.gpu else f"no node stays <= {self.ceiling:.0f}% CPU/memory"
                reason = (
                    f"pod {failed.namespace}/{failed.name} ({failed.cpu_request_m:.0f}m, "
                    f"{failed.mem_request_mi:.0f}Mi) cannot be rescheduled: {why}"
                )
                blocked.append(BlockedNode(node=cand.name, reason=reason))
                annotations[cand.name] = ("blocked", reason)
                continue
            # commit
            saved_bins = bins
            bins = {**bins, **trial}
            bins.pop(cand.name, None)
            for k, v in need.items():
                pdb_budget[k] -= v
            drained_names.add(cand.name)
            targets.update(m.to_node for m in moves)
            drained.append((cand, moves, need, saved_bins))

        # (d) forecast-aware headroom for the autoscaled workload
        reserved = 0
        if reserve_pod is not None and reserve_count > 0:
            reserved = reserve_count
            while True:
                if self._reserve_fits(bins, reserve_pod, reserve_count):
                    break
                if not drained:
                    break
                node, moves, need, previous_bins = drained.pop()
                bins = previous_bins
                for k, v in need.items():
                    pdb_budget[k] += v
                drained_names.discard(node.name)
                reason = f"kept as headroom: P90 forecast needs {reserve_count} more {reserve_pod.app} pod(s)"
                blocked.append(BlockedNode(node=node.name, reason=reason))
                annotations[node.name] = ("blocked", reason)
            targets = {m.to_node for _, mv, _, _ in drained for m in mv}

        actions: list[DrainAction] = []
        for node, moves, _, _ in drained:
            actions.append(
                DrainAction(
                    node=node.name,
                    instance_type=node.instance_type,
                    hourly_cost_usd=node.hourly_cost,
                    cpu_util_15m_pct=round(node.avg_cpu_pct(), 2),
                    mem_util_15m_pct=round(node.avg_mem_pct(), 2),
                    pod_moves=moves,
                    reason=(
                        f"15m avg CPU {node.avg_cpu_pct():.1f}% / mem {node.avg_mem_pct():.1f}% "
                        f"< {self.under:.0f}%; {len(moves)} pod(s) fit elsewhere under {self.ceiling:.0f}%"
                    ),
                )
            )
            annotations[node.name] = ("drain", f"cordon & drain ({len(moves)} pod moves)")
        for t in targets:
            if t not in annotations or annotations[t][0] != "drain":
                annotations[t] = ("target", "receives pods from drained node(s)")
        for n in snap.active_nodes():
            if n.name not in annotations:
                if not n.history_full():
                    annotations[n.name] = ("keep", f"collecting {self.window}m utilisation history")
                elif n.avg_cpu_pct() >= self.under or n.avg_mem_pct() >= self.under:
                    annotations[n.name] = ("keep", "utilised above consolidation threshold")
                else:
                    annotations[n.name] = ("keep", "")

        current = sum(n.hourly_cost for n in snap.active_nodes())
        savings = sum(a.hourly_cost_usd for a in actions)
        plan = ConsolidationPlan(
            generated_at=now,
            nodes_to_drain=actions,
            blocked=blocked,
            candidate_count=len(candidates),
            active_node_count=len(snap.active_nodes()),
            current_hourly_cost_usd=round(current, 4),
            projected_hourly_cost_usd=round(current - savings, 4),
            hourly_savings_usd=round(savings, 4),
            annual_savings_usd=round(savings * HOURS_PER_YEAR, 2),
            savings_pct=round(savings / current * 100.0, 2) if current > 0 else 0.0,
            utilization_ceiling_pct=self.ceiling,
            underutilization_threshold_pct=self.under,
            window_minutes=self.window,
            forecast_reserved_pods=reserved,
            dry_run=dry_run,
        )
        return plan, annotations

    def _reserve_fits(self, bins: dict[str, _Bin], pod: Pod, count: int) -> bool:
        trial = [copy.copy(b) for b in bins.values()]
        trial.sort(key=lambda b: (-b.fill_ratio(), b.node.name))
        for _ in range(count):
            dest = next((b for b in trial if b.fits(pod, self.ceiling)), None)
            if dest is None:
                return False
            dest.add(pod)
        return True


def node_states(snap: ClusterSnapshot, annotations: dict[str, tuple[str, str]], under_pct: float) -> list[NodeState]:
    out: list[NodeState] = []
    for n in sorted(snap.nodes.values(), key=lambda x: (x.status == "terminated", x.pool, x.name)):
        pods = snap.pods_on(n.name) if n.status != "terminated" else []
        cpu_use = sum(p.cpu_usage_m for p in pods)
        mem_use = sum(p.mem_usage_mi for p in pods)
        action, note = annotations.get(n.name, ("removed", "drained & terminated") if n.status == "terminated" else ("keep", ""))
        out.append(
            NodeState(
                name=n.name,
                instance_type=n.instance_type,
                pool=n.pool,  # type: ignore[arg-type]
                hourly_cost_usd=n.hourly_cost,
                status=n.status,  # type: ignore[arg-type]
                cpu_allocatable_m=n.cpu_alloc_m,
                mem_allocatable_mi=n.mem_alloc_mi,
                gpu_allocatable=n.gpu_alloc,
                cpu_requested_m=round(sum(p.cpu_request_m for p in pods), 1),
                mem_requested_mi=round(sum(p.mem_request_mi for p in pods), 1),
                gpu_requested=sum(p.gpu for p in pods),
                cpu_util_pct=round(cpu_use / n.cpu_alloc_m * 100.0, 2) if n.status != "terminated" else 0.0,
                mem_util_pct=round(mem_use / n.mem_alloc_mi * 100.0, 2) if n.status != "terminated" else 0.0,
                cpu_util_15m_pct=round(n.avg_cpu_pct(), 2),
                mem_util_15m_pct=round(n.avg_mem_pct(), 2),
                pod_count=len(pods),
                underutilized=(
                    n.status == "active" and n.history_full()
                    and n.avg_cpu_pct() < under_pct and n.avg_mem_pct() < under_pct
                ),
                plan_action=action,  # type: ignore[arg-type]
                plan_note=note,
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Simulated cluster (DRY_RUN=true)
# --------------------------------------------------------------------------------------
@dataclass
class _AppSpec:
    app: str
    replicas: int
    cpu_m: float
    mem_mi: float
    cpu_use: float  # fraction of request actually used
    mem_use: float
    gpu: int = 0
    namespace: str = "production"
    evictable: bool = True
    pin: list[str] | None = None


WORKLOAD_POD_CPU_M = 250.0
WORKLOAD_POD_MEM_MI = 384.0


class ClusterSimulator:
    """A small but realistic EKS-like cluster whose autoscaled workload follows the proactive arm."""

    DAEMONSETS = [("kube-proxy", 100.0, 128.0), ("node-exporter", 50.0, 64.0), ("fluent-bit", 100.0, 200.0)]

    def __init__(
        self,
        workload_app: str,
        workload_namespace: str,
        initial_workload_pods: int,
        prices: dict[str, float] | None = None,
        window_minutes: int = 15,
        cpu_nodes: int = 8,
        gpu_nodes: int = 3,
        seed: int = 11,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.prices = {k: v["price"] for k, v in INSTANCE_TYPES.items()}
        self.prices.update(prices or {})
        self.window = window_minutes
        self.workload_app = workload_app
        self.workload_namespace = workload_namespace
        self._node_seq = {"cpu": 0, "gpu": 0}
        self._pod_seq = 0
        self.snapshot = ClusterSnapshot(nodes={}, pods=[], pdbs=[])
        self.events: deque[str] = deque(maxlen=50)
        for _ in range(cpu_nodes):
            self._add_node("c6i.xlarge", "baseline")
        for _ in range(gpu_nodes):
            self._add_node("g5.xlarge", "baseline")
        self.baseline_hourly_cost = self.snapshot.hourly_cost()
        self._seed_workloads()
        self.sync_workload(initial_workload_pods, rps=0.0, memory_pressure_pct=40.0)
        self.update_usage(rps=initial_workload_pods * 25.0, memory_pressure_pct=40.0)
        # Pre-fill the rolling windows so the cluster starts in steady state.
        for n in self.snapshot.nodes.values():
            for _ in range(self.window - 1):
                n.cpu_hist.append(n.cpu_hist[-1] if n.cpu_hist else 0.0)
                n.mem_hist.append(n.mem_hist[-1] if n.mem_hist else 0.0)

    # ---- construction helpers -------------------------------------------------------------
    def _add_node(self, instance_type: str, provisioned_by: str) -> Node:
        spec = INSTANCE_TYPES[instance_type]
        pool = spec["pool"]
        self._node_seq[pool] += 1
        prefix = "cpu" if pool == "cpu" else "gpu"
        suffix = "-auto" if provisioned_by == "autoscaler" else ""
        name = f"{prefix}-node{suffix}-{self._node_seq[pool]:02d}"
        node = Node(
            name=name,
            instance_type=instance_type,
            pool=pool,
            hourly_cost=self.prices.get(instance_type, spec["price"]),
            cpu_alloc_m=spec["cpu_m"],
            mem_alloc_mi=spec["mem_mi"],
            gpu_alloc=spec["gpu"],
            provisioned_by=provisioned_by,
            window=self.window,
        )
        self.snapshot.nodes[name] = node
        for ds, cpu, mem in self.DAEMONSETS:
            self.snapshot.pods.append(
                Pod(
                    name=f"{ds}-{name}", namespace="kube-system", app=ds, node=name,
                    cpu_request_m=cpu, mem_request_mi=mem, daemonset=True,
                    cpu_usage_m=cpu * 0.3, mem_usage_mi=mem * 0.6, labels={"app": ds},
                )
            )
        return node

    def _new_pod_name(self, app: str) -> str:
        self._pod_seq += 1
        return f"{app}-{self._pod_seq:05d}"

    def _seed_workloads(self) -> None:
        apps = [
            _AppSpec("checkout", 3, 500.0, 1024.0, 0.35, 0.60, pin=["cpu-node-01", "cpu-node-02", "cpu-node-03"]),
            _AppSpec("redis-primary", 1, 500.0, 2048.0, 0.25, 0.70, namespace="data", pin=["cpu-node-02"]),
            _AppSpec("batch-worker", 2, 1000.0, 1536.0, 0.55, 0.50, namespace="batch", pin=["cpu-node-03", "cpu-node-04"]),
            _AppSpec("payments", 2, 250.0, 512.0, 0.30, 0.50, pin=["cpu-node-01", "cpu-node-04"]),
            _AppSpec("legacy-cron", 1, 100.0, 256.0, 0.20, 0.40, namespace="ops", evictable=False, pin=["cpu-node-05"]),
            _AppSpec("search-api", 4, 500.0, 1024.0, 0.30, 0.55,
                     pin=["cpu-node-05", "cpu-node-06", "cpu-node-07", "cpu-node-08"]),
            _AppSpec("kafka-connect", 2, 1000.0, 2048.0, 0.35, 0.60, namespace="data", pin=["cpu-node-06", "cpu-node-07"]),
            _AppSpec("notifications", 2, 250.0, 512.0, 0.25, 0.45, pin=["cpu-node-08", "cpu-node-05"]),
            _AppSpec("ml-inference", 1, 2000.0, 8192.0, 0.45, 0.65, gpu=1, namespace="ml", pin=["gpu-node-01"]),
            _AppSpec("embedding-batch", 1, 1500.0, 6144.0, 0.40, 0.55, gpu=1, namespace="ml", pin=["gpu-node-02"]),
        ]
        for spec in apps:
            for i in range(spec.replicas):
                node = spec.pin[i % len(spec.pin)] if spec.pin else "cpu-node-01"
                self.snapshot.pods.append(
                    Pod(
                        name=self._new_pod_name(spec.app), namespace=spec.namespace, app=spec.app, node=node,
                        cpu_request_m=spec.cpu_m, mem_request_mi=spec.mem_mi, gpu=spec.gpu,
                        cpu_usage_m=spec.cpu_m * spec.cpu_use, mem_usage_mi=spec.mem_mi * spec.mem_use,
                        evictable=spec.evictable, labels={"app": spec.app},
                    )
                )
        self._usage_profile = {s.app: (s.cpu_use, s.mem_use) for s in apps}
        self.snapshot.pdbs = [
            PDB("checkout-pdb", "production", {"app": "checkout"}, min_available=2),
            PDB("redis-primary-pdb", "data", {"app": "redis-primary"}, max_unavailable=0),
            PDB("payments-pdb", "production", {"app": "payments"}, min_available=1),
            PDB("search-api-pdb", "production", {"app": "search-api"}, min_available=3),
            PDB("kafka-connect-pdb", "data", {"app": "kafka-connect"}, max_unavailable=1),
            PDB("ml-inference-pdb", "ml", {"app": "ml-inference"}, min_available=1),
            PDB(f"{self.workload_app}-pdb", self.workload_namespace, {"app": self.workload_app}, max_unavailable="25%"),
        ]

    # ---- workload dynamics ----------------------------------------------------------------
    def workload_pods(self) -> list[Pod]:
        return [p for p in self.snapshot.pods if p.app == self.workload_app]

    def _schedule(self, pod: Pod) -> str:
        """kube-scheduler LeastAllocated on CPU nodes; provisions a node (cluster autoscaler) if needed."""
        best, best_score = None, math.inf
        for n in self.snapshot.active_nodes():
            if n.pool != "cpu":
                continue
            pods = self.snapshot.pods_on(n.name)
            cpu = sum(p.cpu_request_m for p in pods) + pod.cpu_request_m
            mem = sum(p.mem_request_mi for p in pods) + pod.mem_request_mi
            if cpu > n.cpu_alloc_m or mem > n.mem_alloc_mi:
                continue
            score = cpu / n.cpu_alloc_m + mem / n.mem_alloc_mi
            if score < best_score:
                best, best_score = n, score
        if best is None:
            # A brand-new node starts with an empty utilisation window, so it cannot become a
            # consolidation candidate for 15 minutes (mirrors cluster-autoscaler's scale-down-unneeded-time).
            best = self._add_node("c6i.xlarge", "autoscaler")
            self.events.append(f"cluster-autoscaler provisioned {best.name} (c6i.xlarge)")
        return best.name

    def sync_workload(self, desired: int, rps: float, memory_pressure_pct: float) -> None:
        pods = self.workload_pods()
        if desired > len(pods):
            for _ in range(desired - len(pods)):
                pod = Pod(
                    name=self._new_pod_name(self.workload_app), namespace=self.workload_namespace,
                    app=self.workload_app, node="", cpu_request_m=WORKLOAD_POD_CPU_M,
                    mem_request_mi=WORKLOAD_POD_MEM_MI, labels={"app": self.workload_app},
                )
                pod.node = self._schedule(pod)
                self.snapshot.pods.append(pod)
        elif desired < len(pods):
            remove = len(pods) - desired
            for _ in range(remove):
                pods = self.workload_pods()
                counts: dict[str, int] = {}
                for p in pods:
                    counts[p.node] = counts.get(p.node, 0) + 1
                victim_node = max(counts, key=lambda k: (counts[k], k))
                victim = next(p for p in reversed(pods) if p.node == victim_node)
                self.snapshot.pods.remove(victim)

    def update_usage(self, rps: float, memory_pressure_pct: float) -> None:
        wl = self.workload_pods()
        per_pod_load = rps / (max(len(wl), 1) * 50.0)
        for p in self.snapshot.pods:
            if p.app == self.workload_app:
                frac = 0.15 + 0.85 * min(1.5, per_pod_load)
                p.cpu_usage_m = p.cpu_request_m * frac * float(self.rng.uniform(0.95, 1.05))
                p.mem_usage_mi = p.mem_request_mi * (0.45 + 0.5 * memory_pressure_pct / 100.0)
            elif p.daemonset:
                p.cpu_usage_m = p.cpu_request_m * float(self.rng.uniform(0.2, 0.4))
            elif p.app in self._usage_profile:
                cu, mu = self._usage_profile[p.app]
                p.cpu_usage_m = p.cpu_request_m * cu * float(self.rng.uniform(0.85, 1.15))
                p.mem_usage_mi = p.mem_request_mi * mu * float(self.rng.uniform(0.97, 1.03))
        for n in self.snapshot.nodes.values():
            if n.status != "active":
                continue
            pods = self.snapshot.pods_on(n.name)
            n.cpu_hist.append(sum(p.cpu_usage_m for p in pods) / n.cpu_alloc_m * 100.0)
            n.mem_hist.append(sum(p.mem_usage_mi for p in pods) / n.mem_alloc_mi * 100.0)

    def execute(self, plan: ConsolidationPlan) -> int:
        """Apply a plan to the simulated cluster: cordon, evict & reschedule, terminate."""
        drained = 0
        for action in plan.nodes_to_drain:
            node = self.snapshot.nodes.get(action.node)
            if node is None or node.status != "active":
                continue
            node.status = "cordoned"
            by_name = {p.name: p for p in self.snapshot.pods}
            for mv in action.pod_moves:
                pod = by_name.get(mv.pod)
                if pod is not None:
                    pod.node = mv.to_node
            self.snapshot.pods = [p for p in self.snapshot.pods if not (p.node == node.name and p.daemonset)]
            node.status = "terminated"
            node.cpu_hist.clear()
            node.mem_hist.clear()
            drained += 1
            self.events.append(
                f"drained {node.name} ({node.instance_type}, ${node.hourly_cost:.3f}/hr): "
                f"{len(action.pod_moves)} pod(s) rescheduled"
            )
        return drained


# --------------------------------------------------------------------------------------
# Live cluster adapter (DRY_RUN=false)
# --------------------------------------------------------------------------------------
class LiveClusterAdapter:
    """Builds a ``ClusterSnapshot`` from the Kubernetes API and executes drain plans."""

    def __init__(self, prices: dict[str, float], window_minutes: int = 15, enable_drain: bool = True) -> None:
        self.prices = prices
        self.window = window_minutes
        self.enable_drain = enable_drain
        self._history: dict[str, tuple[deque, deque]] = {}

    def snapshot(self) -> ClusterSnapshot:
        from control_plane.k8s import load_kube_config, parse_cpu_millicores, parse_memory_mebibytes

        client = load_kube_config()
        core = client.CoreV1Api()
        policy = client.PolicyV1Api()
        custom = client.CustomObjectsApi()

        usage_node: dict[str, tuple[float, float]] = {}
        usage_pod: dict[tuple[str, str], tuple[float, float]] = {}
        try:
            for item in custom.list_cluster_custom_object("metrics.k8s.io", "v1beta1", "nodes")["items"]:
                u = item["usage"]
                usage_node[item["metadata"]["name"]] = (parse_cpu_millicores(u["cpu"]), parse_memory_mebibytes(u["memory"]))
            for item in custom.list_cluster_custom_object("metrics.k8s.io", "v1beta1", "pods")["items"]:
                cpu = sum(parse_cpu_millicores(c["usage"]["cpu"]) for c in item["containers"])
                mem = sum(parse_memory_mebibytes(c["usage"]["memory"]) for c in item["containers"])
                usage_pod[(item["metadata"]["namespace"], item["metadata"]["name"])] = (cpu, mem)
        except Exception:  # metrics-server is optional: fall back to requests as usage
            logger.warning("metrics.k8s.io unavailable; using pod requests as usage proxy")

        nodes: dict[str, Node] = {}
        for n in core.list_node().items:
            labels = n.metadata.labels or {}
            itype = labels.get("node.kubernetes.io/instance-type", labels.get("beta.kubernetes.io/instance-type", "unknown"))
            alloc = n.status.allocatable or {}
            gpu = int(alloc.get("nvidia.com/gpu", "0") or 0)
            status = "cordoned" if n.spec.unschedulable else "active"
            node = Node(
                name=n.metadata.name, instance_type=itype, pool="gpu" if gpu > 0 else "cpu",
                hourly_cost=float(self.prices.get(itype, INSTANCE_TYPES.get(itype, {}).get("price", 0.0))),
                cpu_alloc_m=parse_cpu_millicores(alloc.get("cpu")), mem_alloc_mi=parse_memory_mebibytes(alloc.get("memory")),
                gpu_alloc=gpu, status=status, window=self.window,
            )
            nodes[node.name] = node

        pods: list[Pod] = []
        for p in core.list_pod_for_all_namespaces(field_selector="status.phase=Running").items:
            if not p.spec.node_name or p.spec.node_name not in nodes:
                continue
            cpu_req = mem_req = 0.0
            gpu_req = 0
            for c in p.spec.containers:
                req = (c.resources.requests if c.resources and c.resources.requests else {}) or {}
                cpu_req += parse_cpu_millicores(req.get("cpu"))
                mem_req += parse_memory_mebibytes(req.get("memory"))
                gpu_req += int(req.get("nvidia.com/gpu", 0) or 0)
            owners = p.metadata.owner_references or []
            daemonset = any(o.kind == "DaemonSet" for o in owners)
            mirror = "kubernetes.io/config.mirror" in (p.metadata.annotations or {})
            local_storage = any(v.empty_dir is not None for v in (p.spec.volumes or []))
            evictable = bool(owners) and not mirror and not local_storage
            u = usage_pod.get((p.metadata.namespace, p.metadata.name), (cpu_req, mem_req))
            labels = p.metadata.labels or {}
            pods.append(
                Pod(
                    name=p.metadata.name, namespace=p.metadata.namespace,
                    app=labels.get("app", labels.get("app.kubernetes.io/name", p.metadata.name)),
                    node=p.spec.node_name, cpu_request_m=cpu_req, mem_request_mi=mem_req, gpu=gpu_req,
                    cpu_usage_m=u[0], mem_usage_mi=u[1], daemonset=daemonset or mirror,
                    evictable=evictable, labels=labels,
                )
            )

        for name, node in nodes.items():
            cpu_hist, mem_hist = self._history.setdefault(name, (deque(maxlen=self.window), deque(maxlen=self.window)))
            if name in usage_node:
                cu, mu = usage_node[name]
            else:
                on = [p for p in pods if p.node == name]
                cu, mu = sum(p.cpu_usage_m for p in on), sum(p.mem_usage_mi for p in on)
            cpu_hist.append(cu / max(node.cpu_alloc_m, 1.0) * 100.0)
            mem_hist.append(mu / max(node.mem_alloc_mi, 1.0) * 100.0)
            node.cpu_hist = deque(cpu_hist, maxlen=self.window)
            node.mem_hist = deque(mem_hist, maxlen=self.window)
        for gone in set(self._history) - set(nodes):
            del self._history[gone]

        pdbs: list[PDB] = []
        for pdb in policy.list_pod_disruption_budget_for_all_namespaces().items:
            selector = (pdb.spec.selector.match_labels if pdb.spec.selector else None) or {}
            pdbs.append(
                PDB(
                    name=pdb.metadata.name, namespace=pdb.metadata.namespace, selector=selector,
                    disruptions_allowed=(pdb.status.disruptions_allowed if pdb.status else 0) or 0,
                )
            )
        return ClusterSnapshot(nodes=nodes, pods=pods, pdbs=pdbs)

    def execute(self, plan: ConsolidationPlan) -> list[str]:
        """Cordon each node, then evict its pods through the Eviction API (which enforces PDBs server-side)."""
        if not self.enable_drain:
            return ["ENABLE_NODE_DRAIN=false: plan not executed"]
        from control_plane.k8s import load_kube_config

        client = load_kube_config()
        core = client.CoreV1Api()
        log: list[str] = []
        for action in plan.nodes_to_drain:
            try:
                core.patch_node(action.node, {"spec": {"unschedulable": True}})
                log.append(f"cordoned {action.node}")
                for mv in action.pod_moves:
                    body = client.V1Eviction(metadata=client.V1ObjectMeta(name=mv.pod, namespace=mv.namespace))
                    core.create_namespaced_pod_eviction(name=mv.pod, namespace=mv.namespace, body=body)
                    log.append(f"evicted {mv.namespace}/{mv.pod} from {action.node}")
            except Exception as exc:
                logger.exception("drain of %s failed", action.node)
                log.append(f"drain of {action.node} failed: {exc}")
        return log
