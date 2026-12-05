import json
import pytest
from fastapi.testclient import TestClient
from conftest import synth


def client(tmp_path, monkeypatch, mode="offline"):
    synth(700).to_csv(tmp_path / "d.csv", index=False)
    for k, v in dict(ROLL_NO="22I-0123", DATA_MODE=mode, DATASET_PATH=str(tmp_path / "d.csv"), EVIDENCE_PATH=str(tmp_path / "ev"),
                     MLFLOW_TRACKING_URI=f"sqlite:///{tmp_path}/m.db").items():
        monkeypatch.setenv(k, v)
    from nvda import api
    return TestClient(api.app)


def test_endpoints_offline(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "22I-0123"}
        r = c.get("/ready")
        assert r.status_code == 200 and r.json()["model_version"] == "nvda-v1"
        assert c.get("/prediction/latest").status_code == 404
        s = c.get("/agent/status").json()
        assert set(s) == {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected", "last_receipt_id"}
        m = c.get("/metrics").text
        for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected", "nvda_model_retrains_total",
                     "nvda_prediction_latency_seconds", "nvda_submission_failures_total"):
            assert name in m
        assert 'nvda_model_retrains_total{outcome="promoted"}' in m


def test_replay_requires_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("MARKET_API_TOKEN", raising=False)
    monkeypatch.delenv("SESSION_ID", raising=False)
    monkeypatch.delenv("MARKET_API_URL", raising=False)
    client(tmp_path, monkeypatch, "replay")
    from nvda import api
    with pytest.raises(SystemExit, match="replay mode requires"):
        api.build_agent()
