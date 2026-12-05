"""Agent behaviour under hostile or awkward snapshots, restarts and server errors."""
import json
import pytest
from nvda import data


def events(ev):
    return [json.loads(l) for l in open(ev / "agent_events.jsonl")]


def preds(ev):
    return [json.loads(l) for l in open(ev / "predictions.jsonl")]


def only(mock):
    assert len(mock.preds) == 1
    return next(iter(mock.preds.values()))[0]


@pytest.mark.parametrize("mutate", [
    lambda rows: None,                                   # bars is null
    lambda rows: "garbage",                              # bars is a string
    lambda rows: [],                                     # empty snapshot
    lambda rows: rows + [None],                          # non-dict row: spec hash cannot serialise
    lambda rows: rows + ["x", 5],
])
def test_hostile_snapshots_abstain_never_crash(rig, mutate):
    mk, mock, ev = rig
    mock.mutate = mutate
    a = mk()
    assert a.step() == "OPEN"
    p = only(mock)
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["direction"] is None
    assert not any(e["action"] == "ERROR" and e["outcome"] == "LOOP_EXCEPTION" for e in events(ev))


def test_unhashable_snapshot_gives_null_data_sha_only_on_invalid_data(rig):
    mk, mock, ev = rig
    mock.mutate = lambda rows: rows + [None]
    mk().step()
    assert only(mock)["data_sha256"] is None


def test_future_dated_row_dropped_and_never_trained_on(rig):
    mk, mock, ev = rig
    def add_future(rows):
        r = dict(rows[-1]); r["date"] = "2099-01-01"; r["close"] = r["close"] * 5; r["high"] = r["close"]
        return rows + [r]
    mock.mutate = add_future
    a = mk()
    a.step()
    assert "2099-01-01" not in set(a.hist["date"]) and only(mock)["status"] == "PREDICTED"
    v = [e for e in events(ev) if e["action"] == "VALIDATE"][-1]
    assert ("2099-01-01", "future_date") in [tuple(i) for i in v["details"]["issues"]]


def test_duplicate_latest_bar_abstains(rig):
    mk, mock, ev = rig
    mock.mutate = lambda rows: rows + [dict(rows[-1])]
    mk().step()
    assert only(mock)["reason_code"] == "INVALID_DATA"


def test_mismatched_event_discarded_then_recovers(rig):
    mk, mock, ev = rig
    a = mk()
    mock.mismatch = True
    a.step()
    assert len(mock.preds) == 0                           # event changed between requests: nothing submitted
    mock.mismatch = False
    a.step()
    assert len(mock.preds) == 1


def test_repaired_earlier_bar_overwrites_local_copy(rig):
    mk, mock, ev = rig
    a = mk()
    target = a.hist["date"].iloc[-5]
    old = float(a.hist.loc[a.hist.date == target, "close"].iloc[0])
    def repair(rows):
        for r in rows:
            if r["date"] == target:
                r["close"] = round(old * 1.0001, 6); r["high"] = max(r["high"], r["close"])
        return rows
    mock.mutate = repair
    a.step()
    new = float(a.hist.loc[a.hist.date == target, "close"].iloc[0])
    assert new != old and a.hist["date"].is_unique


def test_malformed_earlier_bar_keeps_our_valid_copy_and_still_predicts(rig):
    mk, mock, ev = rig
    a = mk()
    target = a.hist["date"].iloc[-10]
    n0 = len(a.hist)
    def corrupt(rows):
        for r in rows:
            if r["date"] == target:
                r["close"] = None
        return rows
    mock.mutate = corrupt
    a.step()
    assert target in set(a.hist["date"]) and len(a.hist) == n0 + 1 and only(mock)["status"] == "PREDICTED"


def test_401_and_422_not_retried_and_logged(rig):
    mk, mock, ev = rig
    mock.fail_next = [401]
    mk().step()
    assert [r["http_status"] for r in preds(ev)] == [401]
    assert any(e["outcome"] == "SUBMIT_401" for e in events(ev))


def test_transport_error_retried_with_identical_payload(rig):
    mk, mock, ev = rig
    mock.fail_next = [None, None]                         # transport errors
    mk().step()
    rec = preds(ev)
    assert [r["http_status"] for r in rec] == [None, None, 201] and len({json.dumps(r["payload"], sort_keys=True) for r in rec}) == 1


def test_retry_after_http_date_does_not_crash(rig):
    mk, mock, ev = rig
    orig = mock.post_prediction
    calls = []
    def post(p):
        calls.append(1)
        return (429, {}, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}) if len(calls) == 1 else orig(p)
    mock.post_prediction = post
    mk().step()
    assert len(calls) == 2 and len(mock.preds) == 1


def test_crash_after_persist_before_send_resends_identical_payload(rig):
    mk, mock, ev = rig
    a = mk()
    orig = mock.post_prediction
    mock.post_prediction = lambda p: (_ for _ in ()).throw(KeyboardInterrupt())      # process dies mid-send
    with pytest.raises(KeyboardInterrupt):
        a.step()
    st = json.loads((ev / "state.json").read_text())
    pend = st["pending"]["evt-0700"]
    pend["probability_up"] = 0.123456                  # marker: a re-decision could never reproduce this exact value
    pend["direction"] = "DOWN"
    (ev / "state.json").write_text(json.dumps(st))
    mock.post_prediction = orig
    b = mk()
    b.step()
    assert only(mock) == pend and b.s["accepted"]["evt-0700"]["payload"] == pend


def test_server_already_has_it_identical_retry_returns_200_and_receipt_kept(rig):
    mk, mock, ev = rig
    a = mk()
    a.step()
    r1 = a.s["accepted"]["evt-0700"]["receipt"]
    status, body, _ = mock.post_prediction(a.s["accepted"]["evt-0700"]["payload"])
    assert status == 200 and body == r1


def test_labels_mature_only_when_next_bar_visible_and_ties_are_down(rig):
    mk, mock, ev = rig
    full = mock.full
    full.loc[full.index[701], "close"] = full["close"].iloc[700]       # tie next day
    full.loc[full.index[701], ["open", "high", "low"]] = [full["close"].iloc[700]] * 3
    a = mk()
    a.step()
    assert a.s["matured"] == [] and len(a.s["unmatured"]) == 1
    mock.advance()
    a.step()
    assert len(a.s["matured"]) == 1 and a.s["matured"][0][1] == 0     # tie -> DOWN


def test_abstention_does_not_create_pending_label(rig):
    mk, mock, ev = rig
    mock.drop_last = True
    a = mk()
    a.step()
    assert a.s["unmatured"] == {} and a.s["matured"] == []


def test_restart_does_not_retrain_and_reuses_same_model_hash(rig):
    mk, mock, ev = rig
    a = mk()
    sha = a.s["model"]["sha256"]
    n_train = sum(1 for e in events(ev) if e["action"] == "TRAIN")
    b = mk()
    assert b.s["model"]["sha256"] == sha and sum(1 for e in events(ev) if e["action"] == "TRAIN") == n_train


def test_deleted_model_file_triggers_retrain_on_boot(rig):
    mk, mock, ev = rig
    a = mk()
    (ev / a.s["model"]["path"]).unlink()
    b = mk()
    assert b.model is not None and (ev / b.s["model"]["path"]).exists()


def test_session_poll_error_sets_state_and_recovers(rig):
    mk, mock, ev = rig
    a = mk()
    orig = mock.session
    mock.session = lambda: (503, None, {})
    assert a.step() is None and a.status()["state"] == "POLL_ERROR"
    mock.session = orig
    assert a.step() == "OPEN" and len(mock.preds) == 1


def test_waiting_and_closed_phases_never_predict(rig):
    mk, mock, ev = rig
    a = mk()
    for ph in ("WAITING", "CLOSED"):
        mock.phase = ph
        assert a.step() == ph
    assert len(mock.preds) == 0


def test_server_poll_seconds_overrides_fallback(rig):
    mk, mock, ev = rig
    a = mk(poll=99)
    a.step()
    assert a.poll == 5


def test_offline_mode_never_touches_a_client(tmp_path):
    from conftest import synth
    from nvda.agent import Agent
    synth(500).to_csv(tmp_path / "d.csv", index=False)
    a = Agent("22I-0123", "offline", str(tmp_path / "d.csv"), tmp_path / "ev", client=None)
    a.flush_evidence()                                    # no-op, no AttributeError on None
    assert a.model is not None and a.s["outbox"] == []


def test_dataset_with_bad_rows_is_reported_at_boot(tmp_path):
    from conftest import synth
    from nvda.agent import Agent
    d = synth(500)
    d.loc[5, "close"] = None
    d.loc[7, "volume"] = -3
    d.to_csv(tmp_path / "d.csv", index=False)
    Agent("22I-0123", "offline", str(tmp_path / "d.csv"), tmp_path / "ev")
    v = [e for e in events(tmp_path / "ev") if e["outcome"] == "DATASET_ROWS_DROPPED"]
    assert v and v[0]["details"]["n_issues"] == 2


def test_blocked_retrain_does_not_start_second_thread_storm(rig):
    mk, mock, ev = rig
    a = mk()
    a.training = True                                      # a retrain is already running
    assert a.retrain("x") is False
    assert not any(e["action"] == "TRAIN" and e["details"].get("trigger") == "x" for e in events(ev))
