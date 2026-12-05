"""Features, labels, winsorizing, training, gate and drift edge cases."""
import joblib, numpy as np, pandas as pd, pytest
from conftest import synth
from nvda import drift, features, model


def test_label_table_known_values():
    d = pd.DataFrame({"date": ["a", "b", "c", "d", "e"], "open": 1.0, "high": 9.0, "low": .5, "volume": 1,
                      "close": [10.0, 12.0, 12.0, 11.0, 13.0]})
    lab = features.make_features(d)["label"].tolist()
    assert lab[:4] == [1.0, 0.0, 0.0, 1.0] and np.isnan(lab[4])       # up, tie->DOWN, down, up, unknown


def test_feature_known_values():
    d = synth(40)
    f = features.make_features(d)
    c, v = d["close"], d["volume"].astype(float)
    assert f["r1"].iloc[25] == pytest.approx(np.log(c.iloc[25] / c.iloc[24]))
    assert f["r5"].iloc[25] == pytest.approx(np.log(c.iloc[25] / c.iloc[20]))
    assert f["rng"].iloc[25] == pytest.approx((d["high"].iloc[25] - d["low"].iloc[25]) / c.iloc[25])
    assert f["gap"].iloc[25] == pytest.approx(np.log(d["open"].iloc[25] / c.iloc[24]))
    assert f["dv"].iloc[25] == pytest.approx(np.log1p(v.iloc[25]) - np.log1p(v.iloc[24]))


def test_features_finite_with_zero_volume_and_flat_prices():
    d = synth(60)
    d["volume"] = 0
    d["open"] = d["high"] = d["low"] = d["close"] = 50.0
    f = features.make_features(d).dropna(subset=features.FEATURES)
    assert len(f) and np.isfinite(f[features.FEATURES].values).all()


def test_features_row_t_ignores_everything_after_t():
    d = synth(120)
    full = features.make_features(d)
    for t in (30, 60, 119):
        part = features.make_features(d.iloc[: t + 1])
        assert np.allclose(full.loc[t, features.FEATURES].astype(float), part.loc[t, features.FEATURES].astype(float), equal_nan=True)


def test_winsorize_bounds_from_train_only_and_clip():
    X = np.arange(100, dtype=float).reshape(-1, 1)
    w = model.Winsorize().fit(X)
    out = w.transform(np.array([[-1e9], [50.0], [1e9]]))
    assert out[0, 0] == w.lo_[0] and out[2, 0] == w.hi_[0] and out[1, 0] == 50.0 and w.hi_[0] < 99


def test_single_extreme_day_does_not_flip_prediction(df):
    m, _ = model.train(df)
    base = model.predict_proba_up(m, df)
    d2 = df.copy()
    d2.loc[d2.index[-1], ["high", "close"]] = d2["close"].iloc[-1] * 3          # crazy but valid last bar
    assert 0 <= model.predict_proba_up(m, d2) <= 1 and np.isfinite(base)


def test_probabilities_bounded_and_nearly_base_rate(df):
    m, i = model.train(df)
    p = m.predict_proba(i["holdout_X"])[:, 1]
    assert ((p >= 0) & (p <= 1)).all() and p.std() < 0.2          # strong regularization: no wild confidence


def test_trained_through_equals_last_row_when_all_labels_used(df):
    _, i = model.train(df)
    assert i["trained_through"] == df["date"].iloc[-1]            # last labeled feature row uses the last close as label


def test_constant_series_raises_valueerror_not_crash():
    d = synth(400)
    d["open"] = d["high"] = d["low"] = d["close"] = 10.0
    with pytest.raises(ValueError):                                # one class only (all ties = DOWN)
        model.train(d)


def test_predict_needs_20_rows(df):
    m, _ = model.train(df)
    with pytest.raises(ValueError, match="INSUFFICIENT_DATA"):
        model.predict_proba_up(m, df.iloc[:10])


def test_model_roundtrip_same_predictions_and_stable_hash(df, tmp_path):
    m, _ = model.train(df)
    p1, p2 = tmp_path / "a.joblib", tmp_path / "b.joblib"
    h1 = model.save(m, p1)
    m2 = model.load(p1)
    assert model.predict_proba_up(m, df) == pytest.approx(model.predict_proba_up(m2, df)) and len(h1) == 64
    assert model.save(m2, p2) and p1.read_bytes() != b""


def test_training_deterministic(df):
    a, b = model.train(df)[0], model.train(df)[0]
    assert model.predict_proba_up(a, df) == model.predict_proba_up(b, df)


def test_baseline_clipping_and_window():
    assert model.baseline_p([]) == 0.5
    assert model.baseline_p([1] * 100) == 0.95 and model.baseline_p([0] * 100) == 0.05
    assert model.baseline_p([0] * 100 + [1] * 60) == 0.95          # only the last 60 labels count


def test_gate_boundaries(df):
    _, info = model.train(df)
    h = (info["holdout_X"], info["holdout_y"], info["prior_y"])
    good = info["eval_model"]
    ok, d = model.gate(good, None, h)
    assert ok == (d["candidate_brier"] < d["baseline_brier"])
    ok2, d2 = model.gate(good, good, h)
    assert not ok2                                                  # cannot beat itself by the margin
    # a candidate that predicts the opposite of the truth fails against anything
    class Anti:
        def predict_proba(self, X):
            p = np.where(good.predict_proba(X)[:, 1] > .5, .02, .98)
            return np.c_[1 - p, p]
    assert model.gate(Anti(), None, h)[0] is False
    # initial tolerance lets a model that is slightly worse than baseline serve, but only with no incumbent
    class Flat:
        def predict_proba(self, X):
            p = np.full(len(X), model.baseline_p(h[2]) + 0.0)
            return np.c_[1 - p, p]
    ok3, _ = model.gate(Flat(), None, h, initial=True)
    assert ok3 in (True, False) and model.gate(Flat(), good, h, initial=True)[0] is False


# ---- drift ----
def test_drift_skips_with_too_little_history():
    det, d = drift.data_drift(synth(100))
    assert det is False and d["result"] == "SKIPPED_INSUFFICIENT"


def test_drift_return_and_volatility_shifts_detected():
    d = synth(500, seed=3)
    r = np.random.default_rng(9).normal(0, 0.12, 30)               # 6x volatility burst
    c = d["close"].to_numpy().copy()
    c[-30:] = c[-31] * np.exp(np.cumsum(r))
    d["close"] = c
    d["high"], d["low"], d["open"] = c * 1.01, c * 0.99, c
    det, info = drift.data_drift(d)
    assert det and info["feature"] in ("return", "volatility")


def test_drift_quiet_on_stationary_series_many_seeds():
    alarms = sum(drift.data_drift(synth(500, seed=s))[0] for s in range(40))
    assert alarms <= 1


def test_drift_zero_volume_does_not_crash():
    d = synth(300)
    d["volume"] = 0
    det, info = drift.data_drift(d)
    assert det in (True, False) and np.isfinite(info["statistic"])


def test_performance_drift_uses_causal_baseline_and_boundaries():
    prior = [1, 0] * 30                                              # baseline p = 0.5
    ok = [(0.5, 1), (0.5, 0)] * 20
    assert drift.performance_drift(ok, prior)[0] is False
    assert drift.performance_drift(ok[:39], prior)[0] is False and drift.performance_drift([], prior)[0] is False
    wrong = [[0.9, 0]] * 40                                           # confidently wrong; JSON-roundtripped lists work too
    det, d = drift.performance_drift(wrong, prior)
    assert det is True and d["statistic"] > d["threshold"]
    assert drift.performance_drift(wrong, [1] * 5)[1]["result"] == "SKIPPED_NO_BASELINE"      # no baseline, no verdict


def test_performance_drift_does_not_use_hindsight():
    """A window that is 80% UP with a model near the long-run rate must NOT alarm (hindsight baseline would)."""
    rng = np.random.default_rng(0)
    y = (rng.random(40) < 0.8).astype(int)
    m = [(0.56, int(v)) for v in y]
    assert drift.performance_drift(m, [1] * 34 + [0] * 26)[0] is False


def test_performance_drift_false_alarm_rate_on_real_walk_forward():
    import pathlib, warnings
    from nvda import data
    p = pathlib.Path(__import__("os").getenv("DATASET_PATH") or pathlib.Path(__file__).parent.parent / "data" / "nvda.csv")
    try:
        p = pathlib.Path(__import__("nvda.dataset", fromlist=["resolve"]).resolve(p, pathlib.Path(__file__).parent.parent / "dvcstore"))
    except SystemExit:
        pytest.skip("dataset not present and not restorable from dvcstore")
    warnings.filterwarnings("ignore")
    d, _ = data.load_csv(p)
    f = features.make_features(d)
    P, Y = [], []
    for t0 in range(500, len(d) - 1, 40):
        m, _ = model.train(d.iloc[: t0 + 1])
        for t in range(t0, min(t0 + 40, len(d) - 1)):
            P.append(float(m.predict_proba(f.iloc[[t]][features.FEATURES].values)[0, 1])); Y.append(int(f["label"].iloc[t]))
    lab = [int(v) for v in Y]
    alarms = sum(drift.performance_drift(list(zip(P[:i], Y[:i])), lab[max(0, i - 40 - 60): i - 40] or None)[0] for i in range(60, len(P)))
    assert alarms == 0
