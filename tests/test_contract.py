"""Wire/evidence contract from the assignment, checked on what the agent actually wrote and sent."""
import hashlib, json, math, re
import httpx, pytest
from nvda import data
from nvda.client import Client

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT", "PREDICT",
           "SUBMIT", "ABSTAIN", "ERROR"}
RFC3339 = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
ENVELOPE = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status", "direction",
            "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}
EVID = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action", "outcome", "model_version", "details"}


def run_events(rig, n=3, shock=False):
    mk, mock, ev = rig
    if shock:
        mock.full.loc[mock.full.index[665:], "volume"] *= 30
    a = mk()
    for _ in range(n):
        a.step()
        mock.advance()
    mock.phase = "CLOSED"                                   # no new events; just drain the evidence queue
    for _ in range(6):
        a.step()
    return a, mock, ev


def test_prediction_envelope_contract(rig):
    a, mock, ev = run_events(rig, 3)
    for p, _ in mock.preds.values():
        assert set(p) == ENVELOPE and p["schema_version"] == "1.0" and p["symbol"] == "NVDA"
        assert p["status"] == "PREDICTED" and p["direction"] in ("UP", "DOWN")
        assert math.isfinite(p["probability_up"]) and 0 <= p["probability_up"] <= 1
        assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
        assert p["trained_through"] <= p["as_of"] < p["target_date"]
        assert re.fullmatch(r"[0-9a-f]{64}", p["model_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", p["data_sha256"])
        assert isinstance(p["drift_detected"], bool) and p["reason_code"] == "OK"


def test_hashes_match_actual_artifacts(rig):
    a, mock, ev = run_events(rig, 2)
    for eid, (p, _) in mock.preds.items():
        snap = json.loads((ev / "snapshots" / f"{eid}.json").read_text())
        assert p["data_sha256"] == data.canonical_sha256(snap["bars"])           # hash of the RECEIVED snapshot
        assert p["model_sha256"] == data.file_sha256(ev / a.s["model"]["path"])  # hash of the serialized model file
        assert p["model_version"] == a.s["model"]["version"]


def test_abstention_envelope_contract(rig):
    mk, mock, ev = rig
    mock.drop_last = True
    mk().step()
    p = mock.preds["evt-0700"][0]
    assert set(p) == ENVELOPE and p["status"] == "ABSTAINED" and p["direction"] is None and p["probability_up"] is None
    assert p["reason_code"] in {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
    assert isinstance(p["drift_detected"], bool)


def test_predictions_jsonl_required_fields_and_no_secrets(rig):
    a, mock, ev = run_events(rig, 2)
    raw = (ev / "predictions.jsonl").read_text()
    for l in raw.splitlines():
        r = json.loads(l)
        assert set(r) == {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status", "receipt", "error"}
        assert RFC3339.match(r["timestamp_utc"]) and r["attempt_no"] >= 1 and r["receipt"]["status"] == "ACCEPTED"
    assert "Bearer" not in raw and "token" not in raw.lower()


def test_agent_events_jsonl_fields_and_actions(rig):
    a, mock, ev = run_events(rig, 3, shock=True)
    rows = [json.loads(l) for l in (ev / "agent_events.jsonl").read_text().splitlines()]
    assert rows and all(set(r) == EVID and r["action"] in ACTIONS and r["outcome"] and isinstance(r["details"], dict) for r in rows)
    got = {r["action"] for r in rows}
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT", "TRAIN", "QUALITY_CHECK"} <= got and ({"PROMOTE", "REJECT"} & got)


def test_central_evidence_contract(rig):
    a, mock, ev = run_events(rig, 3, shock=True)
    ids = [e["evidence_id"] for e in mock.events]
    assert mock.events and len(ids) == len(set(ids))
    for e in mock.events:
        assert set(e) == EVID and e["schema_version"] == "1.0" and e["roll_no"] == "22I-0123" and e["session_id"] == "s1"
        assert 0 < len(e["evidence_id"]) <= 128 and RFC3339.match(e["timestamp_utc"]) and e["action"] in ACTIONS
        assert len(json.dumps(e).encode()) < 64 * 1024 and isinstance(e["details"], dict)
        assert e["event_id"] is None or re.fullmatch(r"evt-\d+", e["event_id"])
    drift_checks = [e for e in mock.events if e["action"] == "DRIFT_CHECK"]
    assert len(drift_checks) == 3                                              # one DRIFT_CHECK per processed event
    assert all("data" in d["details"] and "threshold" in d["details"]["data"] for d in drift_checks)


def test_retrain_evidence_has_trigger_cutoff_and_gate_details(rig):
    a, mock, ev = run_events(rig, 3, shock=True)
    by = {}
    for e in mock.events:
        by.setdefault(e["action"], []).append(e)
    req = by["RETRAIN_REQUESTED"][0]["details"]
    assert req["trigger_evidence_id"] and req["data_version"]
    tr = [e for e in by["TRAIN"] if e["details"].get("trigger") == req["trigger_evidence_id"]][0]["details"]
    assert tr["data_sha256"] and tr["label_cutoff"] and "mlflow_run_id" in tr
    q = [e for e in by["QUALITY_CHECK"] if e["details"].get("trigger") == req["trigger_evidence_id"]][0]["details"]
    assert {"candidate_brier", "baseline_brier", "margin"} <= set(q)
    if "PROMOTE" in by:
        p = by["PROMOTE"][-1]["details"]
        assert p["serving"] is True and p["new_sha256"] and p["new_version"]


def test_receipts_file_has_payload_status_receipt(rig):
    a, mock, ev = run_events(rig, 2)
    rows = [json.loads(l) for l in (ev / "agent_receipts.jsonl").read_text().splitlines()]
    assert rows and all(set(r) == {"timestamp_utc", "payload", "http_status", "receipt", "error"} for r in rows)
    assert all(r["http_status"] in (200, 201) and r["receipt"]["status"] == "ACCEPTED" for r in rows)


def test_no_evidence_calls_in_offline_mode(tmp_path):
    from conftest import synth
    from nvda.agent import Agent

    class Boom:
        def __getattr__(self, n):
            raise AssertionError("offline mode contacted the central API")
    synth(500).to_csv(tmp_path / "d.csv", index=False)
    a = Agent("22I-0123", "offline", str(tmp_path / "d.csv"), tmp_path / "ev", Boom())
    a.flush_evidence()
    assert a.s["outbox"] == []


# ---- real HTTP client against a fake transport ----
def make_client(handler):
    return Client("http://x/", "SECRET", transport=httpx.MockTransport(handler))


def test_client_sends_bearer_and_base_without_v1():
    seen = []
    def h(req):
        seen.append(req)
        return httpx.Response(200, json={"ok": 1})
    c = make_client(h)
    c.session(); c.bars(750); c.post_prediction({"a": 1}); c.post_event({"b": 2})
    assert [r.method for r in seen] == ["GET", "GET", "POST", "POST"]
    assert [r.url.path for r in seen] == ["/v1/session", "/v1/bars", "/v1/predictions", "/v1/agent-events"]
    assert all(r.headers["authorization"] == "Bearer SECRET" for r in seen)
    assert seen[1].url.params["limit"] == "750" and seen[2].headers["content-type"] == "application/json"


def test_client_returns_status_body_and_lowercase_headers():
    c = make_client(lambda r: httpx.Response(429, json={"error_code": "RATE"}, headers={"Retry-After": "3"}))
    st, body, hd = c.post_prediction({})
    assert st == 429 and body["error_code"] == "RATE" and hd["retry-after"] == "3"


def test_client_transport_error_and_non_json_body():
    def boom(req):
        raise httpx.ConnectError("down")
    assert make_client(boom).session()[0] is None
    st, body, _ = make_client(lambda r: httpx.Response(502, text="<html>bad gateway</html>")).session()
    assert st == 502 and body is None
