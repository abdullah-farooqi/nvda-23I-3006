import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import file_sha256
from .features import FEATURES, make_features

HOLDOUT = 0.2          # last 20% of labeled rows = chronological holdout
MIN_ROWS = 200         # below this we refuse to train (INSUFFICIENT_DATA)
GATE_MARGIN = 0.0005   # candidate must beat incumbent Brier by this on the same holdout
# Strong L2 (C small): daily direction is nearly noise, so shrink toward the base rate. Chosen from C in
# {1e-3..1} as the setting that stays at/below baseline on both DVC snapshots (see DECISIONS.md).
C = 0.001
INITIAL_TOL = 0.002    # first-ever model may be at most this much worse than baseline (something must serve)
BASE_WINDOW = 60       # spec baseline: UP fraction over <=60 labels, clipped


def baseline_p(labels):
    return float(np.clip(np.mean(labels[-BASE_WINDOW:]), 0.05, 0.95)) if len(labels) else 0.5


def _xy(df):
    f = make_features(df).dropna(subset=FEATURES + ["label"])
    return f, f[FEATURES].values, f["label"].values.astype(int)


def evaluate(model, X, y, history_labels):
    """Brier/accuracy of model vs the causal baseline (rolling UP-fraction) on (X, y)."""
    p = model.predict_proba(X)[:, 1]
    base = np.array([baseline_p(np.concatenate([history_labels, y[:i]])) for i in range(len(y))])
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
            "accuracy": float(((p > 0.5) == y).mean()), "baseline_brier": brier_score_loss(y, base), "n": int(len(y))}


HALF_LIFE = 250        # rows: a row this old counts half as much, so a recent regime shift is visible to a retrain


class Winsorize(BaseEstimator, TransformerMixin):
    """Clip each feature to the training 1st-99th percentile so one extreme day (or a malformed-but-valid bar)
    cannot dominate the scaler or the fit. Bounds come from training data only."""

    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.percentile(X, [1, 99], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


def _pipe(C):
    return make_pipeline(Winsorize(), StandardScaler(), LogisticRegression(C=C, max_iter=500))


def _fit(X, y, C):
    w = 0.5 ** ((len(y) - 1 - np.arange(len(y))) / HALF_LIFE)
    return _pipe(C).fit(X, y, logisticregression__sample_weight=w)


def train(df, C=C):
    """Fit on all but the chronological holdout; report holdout metrics; then refit on everything.
    trained_through = date of last labeled row actually used (label = next close, so it is that date's next row)."""
    f, X, y = _xy(df)
    if len(y) < MIN_ROWS:
        raise ValueError(f"INSUFFICIENT_DATA: {len(y)} labeled rows < {MIN_ROWS}")
    cut = int(len(y) * (1 - HOLDOUT))
    m = _fit(X[:cut], y[:cut], C)
    metrics = evaluate(m, X[cut:], y[cut:], y[:cut])
    final = _fit(X, y, C)
    # last labeled feature row is t; its label uses close at t+1, so cutoff = that next row's date
    idx = df.index[df["date"] == f["date"].iloc[-1]][0]
    return final, {**metrics, "eval_model": m, "trained_through": df["date"].iloc[idx + 1], "holdout_start": f["date"].iloc[cut],
                   "holdout_X": X[cut:], "holdout_y": y[cut:], "prior_y": y[:cut]}


def gate(cand, incumbent, holdout, initial=False):
    """Promote iff candidate beats the baseline AND (no incumbent OR beats incumbent by GATE_MARGIN)
    on the same recent holdout. Returns (passed, details)."""
    X, y, prior = holdout
    c = evaluate(cand, X, y, prior)
    d = {"candidate_brier": c["brier"], "baseline_brier": c["baseline_brier"], "margin": GATE_MARGIN, "n": c["n"]}
    ok = c["brier"] < c["baseline_brier"] + (INITIAL_TOL if initial and incumbent is None else 0)
    if incumbent is not None:
        i = evaluate(incumbent, X, y, prior)
        d["incumbent_brier"] = i["brier"]
        ok = ok and c["brier"] < i["brier"] - GATE_MARGIN
    return bool(ok), d


def save(model, path):
    joblib.dump(model, path)
    return file_sha256(path)


def load(path):
    return joblib.load(path)


def predict_proba_up(model, df):
    """Probability UP for the last row of df (needs 20+ valid rows)."""
    f = make_features(df).iloc[[-1]]
    if f[FEATURES].isna().any(axis=None):
        raise ValueError("INSUFFICIENT_DATA")
    return float(model.predict_proba(f[FEATURES].values)[0, 1])
