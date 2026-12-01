from collections import deque
from datetime import datetime

from control_plane.consolidator import (
    PDB,
    BinPackingConsolidator,
    ClusterSimulator,
    ClusterSnapshot,
    Node,
    Pod,
)

NOW = datetime(2026, 1, 7, 3, 0)


def node(name, cpu_pct, mem_pct, pool="cpu", cost=0.17, gpu=0):
    n = Node(name=name, instance_type="c6i.xlarge" if pool == "cpu" else "g5.xlarge", pool=pool,
             hourly_cost=cost, cpu_alloc_m=4000.0, mem_alloc_mi=8000.0, gpu_alloc=gpu)
    n.cpu_hist = deque([cpu_pct] * 15, maxlen=15)
    n.mem_hist = deque([mem_pct] * 15, maxlen=15)
    return n


def pod(name, node_name, cpu, mem, app="web", **kw):
    return Pod(name=name, namespace="default", app=app, node=node_name, cpu_request_m=cpu, mem_request_mi=mem,
               cpu_usage_m=cpu * 0.5, mem_usage_mi=mem * 0.5, labels={"app": app}, **kw)


def test_drains_underutilised_node_onto_peer():
    snap = ClusterSnapshot(
        nodes={"a": node("a", 40, 40), "b": node("b", 10, 10)},
        pods=[pod("p1", "a", 1600, 3200), pod("p2", "b", 400, 800)],
        pdbs=[],
    )
    plan, ann = BinPackingConsolidator().plan(snap, NOW)
    assert [a.node for a in plan.nodes_to_drain] == ["b"]
    assert plan.nodes_to_drain[0].pod_moves[0].to_node == "a"
    assert plan.hourly_savings_usd == 0.17
    assert abs(plan.annual_savings_usd - 0.17 * 8760) < 0.01
    assert ann["b"][0] == "drain"


def test_respects_75_percent_ceiling():
    snap = ClusterSnapshot(
        nodes={"a": node("a", 60, 60), "b": node("b", 20, 20)},
        pods=[pod("p1", "a", 2800, 1000), pod("p2", "b", 400, 400)],  # 2800+400 = 80% > 75%
        pdbs=[],
    )
    plan, _ = BinPackingConsolidator().plan(snap, NOW)
    assert plan.nodes_to_drain == []
    assert "75%" in plan.blocked[0].reason


def test_pdb_blocks_drain():
    snap = ClusterSnapshot(
        nodes={"a": node("a", 40, 40), "b": node("b", 10, 10)},
        pods=[pod("r1", "b", 200, 200, app="redis")],
        pdbs=[PDB("redis-pdb", "default", {"app": "redis"}, max_unavailable=0)],
    )
    plan, _ = BinPackingConsolidator().plan(snap, NOW)
    assert plan.nodes_to_drain == []
    assert "PDB" in plan.blocked[0].reason


def test_bare_pod_blocks_drain():
    snap = ClusterSnapshot(
        nodes={"a": node("a", 40, 40), "b": node("b", 10, 10)},
        pods=[pod("bare", "b", 100, 100, evictable=False)],
        pdbs=[],
    )
    plan, _ = BinPackingConsolidator().plan(snap, NOW)
    assert "not evictable" in plan.blocked[0].reason


def test_gpu_pod_needs_free_gpu_and_cpu_pods_avoid_gpu_nodes():
    snap = ClusterSnapshot(
        nodes={"g1": node("g1", 40, 40, "gpu", 1.006, 1), "g2": node("g2", 10, 10, "gpu", 1.006, 1)},
        pods=[pod("ml1", "g1", 1000, 1000, gpu=1), pod("ml2", "g2", 500, 500, gpu=1)],
        pdbs=[],
    )
    plan, _ = BinPackingConsolidator().plan(snap, NOW)
    assert plan.nodes_to_drain == []
    assert "GPU" in plan.blocked[0].reason


def test_forecast_reserve_rolls_back_drain():
    snap = ClusterSnapshot(
        nodes={"a": node("a", 20, 20), "b": node("b", 10, 10)},
        pods=[pod("p1", "a", 1000, 1000), pod("p2", "b", 400, 400)],
        pdbs=[],
    )
    template = pod("reserve", "", 500, 500)
    plan, _ = BinPackingConsolidator().plan(snap, NOW, reserve_pod=template, reserve_count=8)
    assert plan.nodes_to_drain == []
    assert "headroom" in plan.blocked[0].reason


def test_simulated_cluster_saves_20_to_40_percent():
    cluster = ClusterSimulator("web-api", "production", initial_workload_pods=3)
    plan, _ = BinPackingConsolidator().plan(cluster.snapshot, NOW)
    assert 20.0 <= plan.savings_pct <= 40.0
    drained = cluster.execute(plan)
    assert drained == len(plan.nodes_to_drain)
    # every moved pod now lives on an active node
    active = {n.name for n in cluster.snapshot.active_nodes()}
    assert all(p.node in active for p in cluster.snapshot.pods)
