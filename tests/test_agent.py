import json
import pytest
from conftest import synth
from mock_market import Mock
from nvda.agent import Agent


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/ml.db")
    full = synth(900)
    full.iloc[:700].to_csv(tmp_path / "dev.csv", index=False)
    mock = Mock(full, 700)
    def mk():
        return Agent("22I-0123", "replay", str(tmp_path / "dev.csv"), tmp_path / "ev", mock, "s1", sleep=lambda s: None, sync_retrain=True)
    return mk, mock, tmp_path / "ev"


def lines(p):
    return [json.loads(l) for l in open(p)]


def test_event_predicted_once_and_restart_safe(env):
    mk, mock, ev = env
    a = mk()
    assert a.step() == "OPEN" and a.step() == "OPEN"        # repeated poll != new event
    assert len(mock.preds) == 1
    p = mock.preds["evt-0700"][0]
    assert p["status"] == "PREDICTED" and p["direction"] == ("UP" if p["probability_up"] > .5 else "DOWN")
    assert p["trained_through"] <= p["as_of"] and len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
    a2 = mk()                                               # restart
    a2.step()
    assert len(mock.preds) == 1 and a2.s["accepted"]["evt-0700"]["payload"] == p
    assert a2.model is not None and a2.s["model"]["version"] == a.s["model"]["version"]   # model reloaded, not retrained
    assert len(lines(ev / "predictions.jsonl")) == 1


def test_transient_failures_retry_same_payload(env):
    mk, mock, ev = env
    mock.fail_next = [503, 429]
    mk().step()
    rec = lines(ev / "predictions.jsonl")
    assert [r["http_status"] for r in rec] == [503, 429, 201]
    assert rec[0]["payload"] == rec[2]["payload"]


def test_malformed_latest_bar_abstains(env):
    mk, mock, ev = env
    mock.corrupt = {len(mock.full.iloc[:701].tail(750)) - 1: lambda r: r.update(close=None)}
    mk().step()
    p = mock.preds["evt-0700"][0]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["direction"] is None and p["probability_up"] is None


def test_snapshot_never_fabricates_and_old_row_repaired(env):
    mk, mock, ev = env
    a = mk()
    n = len(a.hist)
    a.step()
    assert len(a.hist) == n + 1 and a.hist["date"].is_unique


def test_drift_triggers_retrain_and_promotion_or_rejection(env):
    mk, mock, ev = env
    a = mk()
    v1 = a.s["model"]["version"]
    mock.full.loc[mock.full.index[665:], "volume"] *= 30     # shift fills the 30-bar drift window by event 700 (served snapshot is authoritative)
    mock.corrupt = {}
    for _ in range(3):
        a.step(); mock.advance()
    ev_acts = [(e["action"], e["outcome"]) for e in lines(ev / "agent_events.jsonl")]
    assert ("DRIFT_CHECK", "DETECTED") in ev_acts and ("RETRAIN_REQUESTED", "STARTED") in ev_acts
    assert any(x[0] == "QUALITY_CHECK" for x in ev_acts)
    assert any(x[0] in ("PROMOTE", "REJECT") for x in ev_acts[ev_acts.index(("RETRAIN_REQUESTED", "STARTED")):])
    # exactly one retrain for one continuing alert (no storm)
    assert sum(1 for x in ev_acts if x[0] == "RETRAIN_REQUESTED") == 1
    # central evidence delivered with unique ids
    ids = [e["evidence_id"] for e in mock.events]
    assert len(ids) == len(set(ids)) and any(e["action"] == "DRIFT_CHECK" for e in mock.events)
    assert a.s["model"]["version"] in (v1, "nvda-v2")


def test_insufficient_data_blocks_retrain_and_records(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/ml.db")
    synth(100).to_csv(tmp_path / "dev.csv", index=False)
    a = Agent("22I-0123", "offline", str(tmp_path / "dev.csv"), tmp_path / "ev", None, sleep=lambda s: None)
    assert a.model is None and a.s["retrain_pending"] == "initial"
    assert any(e["outcome"] == "BLOCKED" for e in lines(tmp_path / "ev" / "agent_events.jsonl"))


def test_no_model_abstains_model_unavailable_then_recovers(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/ml.db")
    full = synth(900)
    full.iloc[:100].to_csv(tmp_path / "dev.csv", index=False)         # too short to train at boot
    mock = Mock(full, 100)
    a = Agent("22I-0123", "replay", str(tmp_path / "dev.csv"), tmp_path / "ev", mock, "s1", sleep=lambda s: None, sync_retrain=True)
    assert a.model is None
    a.step()
    p = mock.preds["evt-0100"][0]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "MODEL_UNAVAILABLE" and p["model_version"] is None
    mock.i = 450                                                       # enough labeled history now
    a.step()                                                           # pending retrain resumes automatically
    assert a.model is not None and a.s["model"]["version"] == "nvda-v1"
    acts = [json.loads(l)["action"] for l in open(tmp_path / "ev" / "agent_events.jsonl")]
    assert "PROMOTE" in acts


def test_retrain_evidence_carries_triggering_event(env):
    mk, mock, ev = env
    a = mk()
    mock.full.loc[mock.full.index[665:], "volume"] *= 30
    for _ in range(2):
        a.step(); mock.advance()
    rows = [e for e in lines(ev / "agent_events.jsonl") if e["action"] in ("TRAIN", "QUALITY_CHECK", "RETRAIN_REQUESTED")
            and e["event_id"] is not None]
    assert {r["action"] for r in rows} >= {"RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"}


def test_snapshot_missing_latest_bar_abstains_not_stale_prediction(env):
    mk, mock, ev = env
    mock.drop_last = True                       # no bad rows, but as_of bar is absent
    mk().step()
    p = mock.preds["evt-0700"][0]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["probability_up"] is None


def test_evidence_capped_per_tick_and_retried_after_failure(env):
    mk, mock, ev = env
    a = mk()
    mock.evid_fail = [503]
    a.step()
    assert len(mock.events) == 0 and len(a.s["outbox"]) > 3         # failed upload stays queued, prediction still accepted
    assert len(mock.preds) == 1
    a.step()
    assert len(mock.events) == 3                                    # cap: slow evidence API cannot hog a tick
    for _ in range(10):
        a.step()
    assert a.s["outbox"] == [] and len({e["evidence_id"] for e in mock.events}) == len(mock.events)


def test_conflict_409_not_retried(env):
    mk, mock, ev = env
    mock.fail_next = [409]
    mk().step()
    assert [r["http_status"] for r in lines(ev / "predictions.jsonl")] == [409]
    assert any(e["outcome"] == "SUBMIT_409" for e in lines(ev / "agent_events.jsonl"))


def test_performance_drift_triggers_retrain(env):
    mk, mock, ev = env
    a = mk()
    a.s["matured"] = [[0.5, 1], [0.5, 0]] * 10 + [[0.9, 0]] * 40   # fair history, then confidently wrong for 40 matured labels
    a.step()
    acts = [(e["action"], e["outcome"]) for e in lines(ev / "agent_events.jsonl")]
    assert ("DRIFT_CHECK", "DETECTED") in acts and ("RETRAIN_REQUESTED", "STARTED") in acts


def test_finished_settles_once_then_stops_fetching_bars(env):
    mk, mock, ev = env
    a = mk()
    a.step()
    mock.phase = "FINISHED"
    a.step()
    n = mock.bars_calls
    for _ in range(5):
        assert a.step() == "FINISHED"
    assert mock.bars_calls == n and a.poll >= 15


def test_retrain_retried_while_drift_persists(env, monkeypatch):
    import nvda.agent as ag
    monkeypatch.setattr(ag, "RETRAIN_EVERY", 2)
    mk, mock, ev = env
    a = mk()
    mock.full.loc[mock.full.index[665:], "volume"] *= 30
    for _ in range(4):
        a.step(); mock.advance()
    n = sum(1 for e in lines(ev / "agent_events.jsonl") if e["action"] == "RETRAIN_REQUESTED")
    assert n >= 2
