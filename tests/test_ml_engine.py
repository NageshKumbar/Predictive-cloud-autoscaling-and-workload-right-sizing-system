import numpy as np
import torch

from common.contracts import FEATURE_COLUMNS, HORIZON_KEYS, QUANTILE_KEYS, TARGET_COLUMNS
from ml_engine.features import FeatureScaler, points_to_matrix
from ml_engine.inference import TrafficForecaster
from ml_engine.model import PatchTST, PatchTSTConfig, QuantileHuberLoss


def test_patchtst_tensor_contract():
    model = PatchTST()
    assert model.config.num_patches == 10
    y = model(torch.randn(4, 60, 7))
    assert y.shape == (4, 2, 3, 2)  # (batch, horizons, targets, quantiles)
    assert torch.all(y[..., 1] >= y[..., 0]), "P90 must never be below P50"


def test_patchtst_rejects_wrong_shape():
    model = PatchTST()
    try:
        model(torch.randn(2, 30, 7))
    except ValueError:
        return
    raise AssertionError("expected ValueError for seq_len=30")


def test_loss_decreases_on_fixed_batch():
    torch.manual_seed(0)
    model = PatchTST(PatchTSTConfig(dropout=0.0))
    loss_fn = QuantileHuberLoss()
    x, y = torch.randn(32, 60, 7), torch.randn(32, 2, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = float(loss_fn(model(x), y))
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert float(loss) < first


def test_pinball_loss_is_zero_for_perfect_forecast():
    y = torch.zeros(2, 2, 3)
    pred = torch.zeros(2, 2, 3, 2)
    assert float(QuantileHuberLoss()(pred, y)) == 0.0


def test_scaler_round_trip_targets():
    rng = np.random.default_rng(0)
    raw = np.abs(rng.normal(100, 30, size=(500, len(FEATURE_COLUMNS))))
    raw[:, 1] = np.clip(raw[:, 1], 0, 100)
    sc = FeatureScaler().fit(raw)
    z = sc.transform(raw)
    back = sc.inverse_targets(z[:, [0, 1, 2]])
    np.testing.assert_allclose(back, raw[:, [0, 1, 2]], rtol=1e-4, atol=1e-3)


def test_points_to_matrix_pads_and_derives_calendar():
    window = [{"timestamp": "2026-01-07T10:00:00", "rps": 10.0, "memory_pressure_pct": 40.0, "queue_depth": 0.0}]
    m = points_to_matrix(window)
    assert m.shape == (60, 7)
    assert np.allclose(m[0], m[-1])


def test_forecaster_fallback_never_crashes(tmp_path):
    f = TrafficForecaster(checkpoint_path=tmp_path / "missing.pt")
    assert f.model_source == "heuristic_fallback"
    window = [
        {"timestamp": f"2026-01-07T10:{i:02d}:00", "rps": 100.0 + i, "memory_pressure_pct": 45.0, "queue_depth": 5.0}
        for i in range(60)
    ]
    out = f.predict(window)
    for hk in HORIZON_KEYS:
        for col in TARGET_COLUMNS:
            assert set(out[hk][col]) == set(QUANTILE_KEYS)
            assert out[hk][col]["p90"] >= out[hk][col]["p50"] >= 0.0


def test_inference_latency_budget(tmp_path):
    """The < 50 ms budget is a steady-state SLO: judge the median of repeated calls so a single
    OS scheduling hiccup (e.g. torch threads still busy from a previous test) cannot fail it."""
    from common.contracts import CHECKPOINT_PATH

    window = [
        {"timestamp": f"2026-01-07T10:{i:02d}:00", "rps": 100.0 + i, "memory_pressure_pct": 45.0, "queue_depth": 5.0}
        for i in range(60)
    ]
    paths = [tmp_path / "missing.pt"] + ([CHECKPOINT_PATH] if CHECKPOINT_PATH.exists() else [])
    for path in paths:
        f = TrafficForecaster(checkpoint_path=path)
        latencies = sorted(f.predict(window)["inference_latency_ms"] for _ in range(9))
        assert latencies[len(latencies) // 2] < 50.0, (f.model_source, latencies)
