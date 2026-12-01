from datetime import datetime

from control_plane.scaler import HPATwin, ProactiveAutoscaler, ScalerConfig

NOW = datetime(2026, 1, 7, 12, 0)


def fc(p50, p90, q50=0.0, q90=0.0):
    h = {
        "rps": {"p50": p50, "p90": p90},
        "memory_pressure_pct": {"p50": 50.0, "p90": 55.0},
        "queue_depth": {"p50": q50, "p90": q90},
    }
    return {"t_plus_5": h, "t_plus_10": h}


def test_scale_up_uses_p90_immediately():
    s = ProactiveAutoscaler(ScalerConfig())
    d = s.decide(NOW, 0.0, fc(p50=400, p90=1000), current_rps=300, current_replicas=6)
    assert d.action == "scale_up"
    assert d.desired_replicas == 20  # ceil(1000 / 50)


def test_queue_backlog_adds_drain_pods():
    s = ProactiveAutoscaler(ScalerConfig())
    d = s.decide(NOW, 0.0, fc(p50=100, p90=100, q90=30_000), current_rps=100, current_replicas=2)
    assert d.queue_drain_pods == 10  # 30k / (50 rps * 60 s)
    assert d.desired_replicas == 12


def test_scale_down_waits_for_cooldown_and_uses_p50_gate():
    s = ProactiveAutoscaler(ScalerConfig())
    s.decide(NOW, 0.0, fc(500, 1000), 500, 2)  # scale up to 20 at t=0
    d = s.decide(NOW, 60.0, fc(100, 150), 100, 20)
    assert d.action == "hold" and d.cooldown_remaining_s > 0
    replicas, first_down = 20, None
    for t in range(120, 1800, 60):
        d = s.decide(NOW, float(t), fc(100, 150), 100, replicas)
        if d.action == "scale_down":
            first_down = first_down if first_down is not None else t
            assert d.desired_replicas >= replicas // 2  # never more than 50% per decision
            assert d.desired_replicas >= 3  # never below the P90 requirement (ceil(150/50))
        replicas = d.desired_replicas
    assert first_down is not None and first_down >= 300  # cooldown + stabilisation respected
    assert replicas == 3


def test_no_flapping_on_noisy_steady_state():
    s = ProactiveAutoscaler(ScalerConfig())
    replicas, changes = 9, 0
    for i in range(60):
        p90 = 430 if i % 2 else 395  # P90 requirement jitters between 8 and 9 pods
        d = s.decide(NOW, i * 60.0, fc(360, p90), 360, replicas)
        if d.desired_replicas != replicas:
            changes += 1
        replicas = d.desired_replicas
    assert changes <= 1


def test_clamped_to_min_and_max():
    s = ProactiveAutoscaler(ScalerConfig())
    assert s.decide(NOW, 0, fc(1e6, 1e6), 1e6, 2).desired_replicas == 50
    s2 = ProactiveAutoscaler(ScalerConfig())
    assert s2.decide(NOW, 0, fc(0, 0), 0, 2).desired_replicas == 2


def test_hpa_twin_cold_start_drops_requests():
    hpa = HPATwin("reactive", ScalerConfig(), initial_replicas=2)
    t = 0.0
    for _ in range(4):  # one minute at 5x the capacity of 2 pods
        t += 15
        hpa.tick(t, 500.0, 15.0)
    assert hpa.dropped_total > 0
    assert hpa.pool.booting or hpa.pool.ready > 2  # it reacted
    # pods ordered at t=15 are not ready before t=60 (45 s cold start)
    assert hpa.pool.ready <= 4


def test_min_replicas_floor_is_honoured_by_hpa():
    hpa = HPATwin("proactive", ScalerConfig(), initial_replicas=2)
    hpa.set_min_replicas(10)
    hpa.tick(15.0, 50.0, 15.0)
    assert hpa.desired == 10
