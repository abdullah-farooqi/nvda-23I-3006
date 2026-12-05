import json
import pytest
from fastapi.testclient import TestClient
from conftest import synth


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    def make(rows=700):
        synth(rows).to_csv(tmp_path / "d.csv", index=False)
        for k, v in dict(ROLL_NO="22I-0123", DATA_MODE="offline", DATASET_PATH=str(tmp_path / "d.csv"), EVIDENCE_PATH=str(tmp_path / "ev")).items():
            monkeypatch.setenv(k, v)
        from nvda import api
        return TestClient(api.app)
    return make


def test_ready_503_without_model_but_health_ok(app_client):
    with app_client(120) as c:                                # too few rows to train
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
        assert c.get("/agent/status").json()["model_version"] is None


def test_metrics_before_first_event_have_required_series(app_client):
    with app_client() as c:
        m = c.get("/metrics").text
        for s in ('nvda_predictions_total{status="PREDICTED"}', 'nvda_predictions_total{status="ABSTAINED"}',
                  'nvda_model_retrains_total{outcome="promoted"}', 'nvda_model_retrains_total{outcome="rejected"}',
                  'nvda_model_retrains_total{outcome="failed"}', "nvda_drift_detected 0.0", "nvda_prediction_latency_seconds_bucket",
                  "nvda_submission_failures_total", "nvda_data_validation_failures_total"):
            assert s in m, s
        assert c.get("/metrics").headers["content-type"].startswith("text/plain")


def test_latest_and_status_reflect_an_attempt_without_secrets(app_client):
    with app_client() as c:
        from nvda import api
        a = api.STATE["agent"]
        a.s["latest"] = {"event_id": "evt-1", "status": "PREDICTED"}
        a.s["last_event_id"], a.s["state"] = "evt-1", "OPEN"
        assert c.get("/prediction/latest").json()["event_id"] == "evt-1"
        s = c.get("/agent/status").json()
        assert s["last_event_id"] == "evt-1" and s["state"] == "OPEN" and "token" not in json.dumps(s).lower()


def test_invalid_data_mode_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_MODE", "banana")
    from nvda import api
    with pytest.raises(SystemExit, match="offline or replay"):
        api.build_agent()


def test_replay_missing_each_credential_named(tmp_path, monkeypatch):
    from nvda import api
    full = dict(MARKET_API_URL="http://x", MARKET_API_TOKEN="t", SESSION_ID="s", ROLL_NO="r", DATA_MODE="replay")
    for missing in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        for k, v in full.items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv(missing)
        with pytest.raises(SystemExit, match=missing):
            api.build_agent()
