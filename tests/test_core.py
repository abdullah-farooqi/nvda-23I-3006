import numpy as np, pytest
from conftest import synth
from nvda import data, features, model


def bars(df):
    return df.to_dict("records")


def test_validation_drops_bad_rows_and_duplicates(df):
    b = bars(df.iloc[:30])
    b[3]["close"] = None
    b[4]["volume"] = -5
    b[5]["high"] = b[5]["low"] - 1
    b.append(dict(b[10]))                       # duplicate date -> both copies dropped
    clean, issues = data.validate_bars(b)
    reasons = dict((d, r) for d, r in issues)
    assert reasons[b[3]["date"]] == "non_numeric" and reasons[b[4]["date"]] == "bad_volume"
    assert reasons[b[5]["date"]] == "ohlc_inconsistent" and reasons[b[10]["date"]] == "duplicate_date"
    assert len(clean) == 30 - 3 - 1 and clean["date"].is_unique and clean["date"].is_monotonic_increasing


def test_label_ties_down_and_last_row_unlabeled(df):
    d = df.iloc[:10].copy()
    d.loc[d.index[6], "close"] = d["close"].iloc[5]    # tie
    f = features.make_features(d)
    assert f["label"].iloc[5] == 0.0 and np.isnan(f["label"].iloc[-1])


def test_no_future_leakage(df):
    """Features at t must not change when rows after t are altered."""
    a = features.make_features(df)
    d2 = df.copy()
    d2.loc[d2.index[500:], ["close", "high", "volume"]] *= 7
    b = features.make_features(d2)
    cols = features.FEATURES
    assert np.allclose(a.loc[:499, cols], b.loc[:499, cols], equal_nan=True)


def test_trained_through_not_after_asof(df):
    m, info = model.train(df)
    assert info["trained_through"] <= df["date"].iloc[-1]


def test_insufficient_data():
    with pytest.raises(ValueError, match="INSUFFICIENT_DATA"):
        model.train(synth(100))


def test_prediction_contract(df):
    m, _ = model.train(df)
    p = model.predict_proba_up(m, df)
    assert 0 <= p <= 1


def test_hash_stable_and_order_independent(df):
    b = bars(df.iloc[:5])
    assert data.canonical_sha256(b) == data.canonical_sha256(b[::-1])


def test_promotion_and_fallback(df):
    _, info = model.train(df)
    inc = info["eval_model"]
    h = (info["holdout_X"], info["holdout_y"], info["prior_y"])
    ok, d = model.gate(inc, None, h)                    # no incumbent: only baseline test
    assert "candidate_brier" in d
    # identical candidate cannot beat incumbent by the margin -> rejected, incumbent keeps serving
    ok2, d2 = model.gate(inc, inc, h)
    assert ok2 is False and d2["candidate_brier"] == d2["incumbent_brier"]


def test_drift_detects_shift_not_noise():
    from nvda import drift
    base = synth(400, seed=1)
    assert drift.data_drift(base)[0] is False
    shifted = synth(400, seed=1)
    shifted.loc[shifted.index[-30:], "volume"] *= 20           # volume shock
    det, d = drift.data_drift(shifted)
    assert det and d["feature"] == "log_volume"


def test_performance_drift():
    from nvda import drift
    fair = [[0.5, 1], [0.5, 0]] * 10
    bad = fair + [[0.9, 0]] * 40
    assert drift.performance_drift(bad)[0] is True
    assert drift.performance_drift(bad[:30])[0] is False
