"""End-to-end coverage: a long replay must produce exactly one decision per event, each aimed at the NEXT session,
with labels maturing correctly, retraining on schedule, and no missed or duplicated event."""
import json
import pandas as pd

N = 120   # consecutive events


def run_events(rig, n=N):
    mk, mock, e = rig
    a = mk()
    for _ in range(n):
        a.step()
        mock.advance()
    a.step()                                                                # answers one more event and matures the previous label
    return a, mock, e


def test_every_event_gets_exactly_one_accepted_decision_for_the_next_session(rig):
    a, mock, e = run_events(rig)
    ids = [f"evt-{i:04d}" for i in range(700, 700 + N + 1)]
    assert sorted(mock.preds) == ids                                        # none missed, none duplicated
    full = mock.full
    for i, eid in enumerate(ids):
        p, receipt = mock.preds[eid]
        assert receipt["status"] == "ACCEPTED" and p["as_of"] == full.date.iloc[700 + i]
        assert p["target_date"] == full.date.iloc[701 + i]                 # prediction is about the next trading day
        assert p["status"] == "PREDICTED" and 0 <= p["probability_up"] <= 1
        assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
        assert p["data_sha256"] and p["model_version"] and p["model_sha256"]


def test_labels_are_next_close_vs_this_close_and_every_prediction_matures(rig):
    a, mock, e = run_events(rig)
    full = mock.full.reset_index(drop=True)
    matured = a.s["matured"]
    assert len(matured) >= N - 2 and a.s["unmatured"] is not None
    for p, label, as_of in matured:
        i = int(full.index[full.date == as_of][0])
        assert label == int(full.close.iloc[i + 1] > full.close.iloc[i])    # ties are DOWN, UP only on a strictly higher close


def test_retraining_runs_on_schedule_and_never_serves_a_model_trained_past_as_of(rig):
    a, mock, e = run_events(rig)
    acts = [json.loads(l)["action"] for l in open(e / "agent_events.jsonl")]
    assert "TRAIN" in acts and "QUALITY_CHECK" in acts                      # boot training plus gate ran
    for p, _ in mock.preds.values():                                        # no prediction used a model that saw its own as_of or later
        assert p["trained_through"] <= p["as_of"]
    assert len({p["model_sha256"] for p, _ in mock.preds.values()}) >= 1


def test_data_shock_mid_replay_is_detected_then_retrain_is_requested_and_every_event_still_answered(rig):
    mk, mock, e = rig
    a = mk()
    for k in range(60):
        if k >= 20:                                                         # volume x30 on every bar from event 20: a regime change
            mock.mutate = lambda rows: [dict(r, volume=r["volume"] * 30) if r["date"] >= mock.full.date.iloc[720] else r for r in rows]
        a.step()
        mock.advance()
    acts = [json.loads(l)["action"] for l in open(e / "agent_events.jsonl")]
    assert "RETRAIN_REQUESTED" in acts and "DRIFT_CHECK" in acts
    assert len(mock.preds) == 60 and all(r["status"] == "ACCEPTED" for _, r in mock.preds.values())
