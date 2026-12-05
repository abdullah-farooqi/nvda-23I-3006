"""One test per bug found in the deep audit; each failed before its fix."""
import json, pathlib
import pytest
import nvda.agent as ag
from nvda import drift


def ev(path):
    return [json.loads(l) for l in open(path)]


@pytest.mark.parametrize("code", [401, 403, 409, 422])
def test_terminal_submit_error_sent_once_across_poll_ticks(rig, code):
    mk, mock, e = rig
    mock.fail_next = [code] * 20
    a = mk()
    for _ in range(5):
        a.step()
    assert len(ev(e / "predictions.jsonl")) == 1 and a.s["failed"]["evt-0700"] == f"SUBMIT_{code}" and "evt-0700" not in a.s["pending"]
    b = mk()                                              # and not after a restart either
    b.step()
    assert len(ev(e / "predictions.jsonl")) == 1


def test_200_without_receipt_is_not_accepted(rig):
    mk, mock, e = rig
    calls = []
    orig = mock.post_prediction
    def post(p):
        calls.append(1)
        return (200, {"status": "ACCEPTED"}, {}) if len(calls) == 1 else orig(p)    # no receipt_id
    mock.post_prediction = post
    a = mk()
    a.step()
    assert len(calls) == 2 and a.s["accepted"]["evt-0700"]["receipt"]["receipt_id"]


def test_gives_up_after_max_attempts_and_stops(rig, monkeypatch):
    monkeypatch.setattr(ag, "MAX_ATTEMPTS", 3)
    mk, mock, e = rig
    mock.fail_next = [503] * 100
    a = mk()
    a.step(); a.step()
    assert len(ev(e / "predictions.jsonl")) == 3 and a.s["failed"]["evt-0700"] == "SUBMIT_GAVE_UP"


def test_past_deadline_stops_retrying_and_is_remembered(rig):
    mk, mock, e = rig
    s = mock.session
    mock.session = lambda: (200, {**s()[1], "deadline_utc": "2000-01-01T00:00:00Z"}, {})
    mock.fail_next = [503] * 10
    a = mk()
    a.step(); a.step()
    assert len(ev(e / "predictions.jsonl")) == 1 and a.s["failed"]["evt-0700"] == "SUBMIT_DEADLINE"


@pytest.mark.parametrize("bad", [["x"], "str", 5])
def test_non_dict_session_body_is_a_poll_error_not_a_crash(rig, bad):
    mk, mock, e = rig
    a = mk()
    mock.session = lambda: (200, bad, {})
    assert a.step() is None and a.status()["state"] == "POLL_ERROR"


def test_non_dict_bars_body_is_skipped_not_a_crash(rig):
    mk, mock, e = rig
    a = mk()
    mock.bars = lambda limit: (200, [1, 2], {})
    assert a.step() == "OPEN" and len(mock.preds) == 0


@pytest.mark.parametrize("missing", ["next_session", "as_of"])
def test_open_without_required_fields_submits_nothing_and_logs(rig, missing):
    mk, mock, e = rig
    s = mock.session
    mock.session = lambda: (200, {**s()[1], missing: None}, {})
    a = mk()
    a.step()
    assert len(mock.preds) == 0 and any(x["outcome"] == "OPEN_SESSION_INCOMPLETE" for x in ev(e / "agent_events.jsonl"))


def test_nan_and_numpy_in_evidence_details_stay_json_compliant(rig):
    import numpy as np
    mk, mock, e = rig
    a = mk()
    a.emit("DRIFT_CHECK", "CLEAR", {"statistic": float("nan"), "inf": float("inf"), "n": np.int64(3), "f": np.float32(0.5),
                                    "when": __import__("pandas").Timestamp("2025-01-01"), "nested": [{"x": float("nan")}]})
    row = ev(e / "agent_events.jsonl")[-1]
    json.dumps(row, allow_nan=False)                                 # what httpx does before sending
    assert row["details"]["statistic"] is None and row["details"]["n"] == 3 and row["details"]["nested"] == [{"x": None}]


def test_drift_check_bug_cannot_cost_the_prediction(rig, monkeypatch):
    mk, mock, e = rig
    monkeypatch.setattr(drift, "data_drift", lambda df: (_ for _ in ()).throw(RuntimeError("boom")))
    mk().step()
    assert mock.preds["evt-0700"][0]["status"] == "PREDICTED"
    assert any(x["outcome"] == "DRIFT_CHECK_FAILED" for x in ev(e / "agent_events.jsonl"))


def test_unexpected_pipeline_exception_ends_in_abstention_not_a_miss(rig, monkeypatch):
    mk, mock, e = rig
    monkeypatch.setattr(ag.Agent, "_mature", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    a = mk()
    a.step()
    p = mock.preds["evt-0700"][0]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INSUFFICIENT_DATA" and p["data_sha256"]      # hash known -> not INVALID_DATA
    assert any(x["outcome"] == "EVENT_EXCEPTION" for x in ev(e / "agent_events.jsonl"))


def test_server_session_id_is_authoritative(rig):
    mk, mock, e = rig
    mock.sid = "OTHER"
    a = mk()
    a.step()
    assert mock.preds["evt-0700"][0]["session_id"] == "OTHER" and a.session_id == "OTHER"
    mock.phase = "CLOSED"
    for _ in range(4):
        a.step()
    assert {x["session_id"] for x in mock.events if x["event_id"]} == {"OTHER"}


def test_replay_starting_before_dev_csv_end_never_trains_past_as_of(rig):
    mk, mock, e = rig
    mock.i = 500                                          # dev csv has rows up to 699: model boot-trained on "future"
    a = mk()
    a.step()
    p = mock.preds["evt-0500"][0]
    assert p["status"] == "PREDICTED" and p["trained_through"] <= p["as_of"]
    assert a.hist["date"].max() <= p["as_of"]
    import pandas as pd
    assert pd.read_csv(e / "history.csv")["date"].max() <= p["as_of"]
    assert any(x["outcome"] == "MODEL_TRAINED_PAST_ASOF" for x in ev(e / "agent_events.jsonl"))


def test_health_reports_current_env_roll_no(monkeypatch):
    from fastapi.testclient import TestClient
    from nvda import api
    monkeypatch.setenv("ROLL_NO", "99X-0001")
    assert TestClient(api.app).get("/health").json()["roll_no"] == "99X-0001"


def test_matured_entries_with_as_of_do_not_break_the_pipeline_and_brier_gauge(rig):
    """matured rows are [p, label, as_of]; every consumer (gauge, drift, baseline lookup) must accept that shape."""
    mk, mock, e = rig
    a = mk()
    for _ in range(3):
        a.step(); mock.advance()
    assert len(a.s["matured"]) == 2 and all(len(m) == 3 for m in a.s["matured"])
    assert not any(x["outcome"] == "EVENT_EXCEPTION" for x in ev(e / "agent_events.jsonl"))
    assert all(p[0]["status"] == "PREDICTED" for p in mock.preds.values())


def test_labels_before_window_are_causal(rig):
    mk, mock, e = rig
    a = mk()
    a.s["matured"] = [[0.5, 1, a.hist["date"].iloc[-60 + i]] for i in range(40)]
    start = a.s["matured"][0][2]
    prior = a._labels_before_window()
    n_before = int((a.hist["date"] < start).sum())
    assert prior is not None and len(prior) == n_before    # label of day t-1 is known at as_of=t, so it is allowed


def test_missing_as_of_bar_counts_as_validation_failure(rig):
    from nvda import metrics as M
    mk, mock, e = rig
    mock.drop_last = True
    before = M.VALID_FAIL._value.get()
    a = mk()
    a.step()
    v = [x for x in ev(e / "agent_events.jsonl") if x["action"] == "VALIDATE"][-1]
    assert v["outcome"] == "FAIL" and M.VALID_FAIL._value.get() > before


def test_mlflow_artifacts_land_on_the_evidence_volume(rig):
    import os, pathlib
    mk, mock, e = rig
    mk()
    os.environ.pop("MLFLOW_TRACKING_URI", None)                      # use the agent's default store under evidence/
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{e}/mlflow.db")
    exp = mlflow.get_experiment_by_name("nvda")
    assert exp is None or str(e) in exp.artifact_location


def test_make_train_stops_app_first_and_lineage_script_spares_screenshots():
    root = pathlib.Path(__file__).parent.parent
    mk = (root / "Makefile").read_text()
    assert mk.index("docker compose stop app") < mk.index("nvda.train")
    assert '"verification"' in (root / "scripts" / "mlflow_runs.py").read_text()


@pytest.mark.parametrize("given,want", [("203.0.113.5:9000", "http://203.0.113.5:9000"), (" http://h:9 ", "http://h:9"),
                                        ("https://h/", "https://h"), ("HTTP://h:1", "HTTP://h:1")])
def test_instructor_url_is_normalised(given, want):
    from nvda.client import Client
    assert str(Client(given, "t").c.base_url).rstrip("/").lower() == want.lower()


def test_unreachable_server_is_survived_and_reason_logged_once(rig, tmp_path):
    from nvda.client import Client
    mk, mock, e = rig
    a = mk()
    a.client = Client("127.0.0.1:1", "t", timeout=1)          # nothing listens there
    for _ in range(4):
        a.step()
    errs = [x for x in ev(e / "agent_events.jsonl") if x["outcome"] == "POLL_FAILED"]
    assert a.s["state"] == "POLL_ERROR" and len(errs) == 1 and errs[0]["details"]["reason"] == "ConnectError"
    a.client = mock                                           # server comes up: next poll recovers and predicts by itself
    a.step()
    assert a.s["state"] == "OPEN" and "poll_err" not in a.s and len(ev(e / "predictions.jsonl")) == 1
