from fastapi.testclient import TestClient

from control_plane.main import app


def test_end_to_end_api():
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["dry_run"] is True

        assert client.get("/").status_code == 200

        window = [
            {"timestamp": f"2026-01-07T10:{i:02d}:00", "rps": 200.0 + i, "memory_pressure_pct": 45.0, "queue_depth": 3.0}
            for i in range(60)
        ]
        f = client.post("/forecast", json={"window": window})
        assert f.status_code == 200
        body = f.json()
        assert body["t_plus_5"]["rps"]["p90"] >= body["t_plus_5"]["rps"]["p50"]
        assert body["inference_latency_ms"] < 50

        # unknown fields are rejected (strict contracts)
        bad = client.post("/forecast", json={"window": window, "foo": 1})
        assert bad.status_code == 422

        s = client.post("/simulation/step").json()
        assert s["step"] == 1
        assert {"reactive", "proactive", "nodes", "consolidation", "kpis", "chart_point"} <= set(s)

        spike = client.post("/simulation/inject-spike", json={"kind": "flash_surge", "magnitude": 5.0})
        assert spike.status_code == 200
        s = client.post("/simulation/step?steps=10").json()
        assert s["step"] == 11
        assert s["active_event"]["kind"] == "flash_surge"
        assert s["kpis"]["dropped_requests_prevented"] >= 0

        plan = client.get("/consolidation-plan").json()
        assert plan["utilization_ceiling_pct"] == 75.0

        state = client.get("/simulation/state").json()
        assert len(state["history"]) == 12

        metrics = client.get("/metrics").text
        for name in ("sim_requests_per_second", "sim_memory_pressure_pct", "sim_queue_depth",
                     "autoscaler_forecast_rps", "consolidator_hourly_cost_usd"):
            assert name in metrics

        r = client.post("/simulation/reset").json()
        assert r["step"] == 0
