from common.contracts import FEATURE_COLUMNS
from data_pipeline.simulator import SimulatorConfig, TelemetrySimulator, generate_historical


def test_historical_has_20160_rows_and_contract_columns():
    df = generate_historical(days=14, path=None)
    assert len(df) == 20_160
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert df["rps"].min() > 0
    assert df["memory_pressure_pct"].between(0, 100).all()
    assert (df["queue_depth"] >= 0).all()


def test_overnight_trough_is_about_80_percent_below_peak():
    sim = TelemetrySimulator(SimulatorConfig(flash_crowds_per_day=0, noise_pct=0.0))
    peak = sim.diurnal_rps(sim.config.start.replace(hour=14))
    trough = sim.diurnal_rps(sim.config.start.replace(hour=2))
    assert 0.15 < trough / peak < 0.25


def test_injected_flash_surge_reaches_magnitude():
    sim = TelemetrySimulator(SimulatorConfig(flash_crowds_per_day=0))
    ev = sim.inject_event("flash_surge", magnitude=5.0)
    assert ev.factor(ev.start_minute) > 1.0  # immediate
    assert abs(ev.factor(ev.start_minute + ev.ramp) - 5.0) < 1e-9


def test_queue_builds_when_capacity_is_short():
    sim = TelemetrySimulator(SimulatorConfig(flash_crowds_per_day=0))
    points = [sim.next_point(current_capacity=10.0) for _ in range(5)]
    assert points[-1]["queue_depth"] > points[0]["queue_depth"] > 0
