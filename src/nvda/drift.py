"""Drift = distribution shift (KS) in log-return, 10d volatility and log-volume between the training
reference and the latest WINDOW bars, or performance drift (rolling Brier worse than baseline) on matured labels.
Thresholds are frozen here; see DECISIONS.md."""
import numpy as np
from scipy.stats import ks_2samp

WINDOW = 30          # recent bars compared
MIN_REF = 100
REF_MAX = 250
# Per-feature KS thresholds, set above the 99th pct of KS on real NVDA history (return .28, vol .56, volume .71);
# volatility/volume are autocorrelated so their KS is naturally higher than for returns.
KS_THRESHOLD = {"return": 0.40, "volatility": 0.65, "log_volume": 0.75}
BRIER_WINDOW = 40    # matured predictions
BRIER_MARGIN = 0.03  # model Brier must exceed the CAUSAL baseline Brier by this to flag. On real NVDA walk-forward
                     # predictions the normal gap over 40 predictions has p99 +0.013 and max +0.021 (0% false alarms)
BASE_LABELS = 60     # baseline = UP fraction of the (up to) 60 labels BEFORE the window, same rule as the spec baseline


def _series(df):
    r = np.log(df["close"]).diff()
    return {"return": r, "volatility": r.rolling(5).std(), "log_volume": np.log1p(df["volume"].astype(float))}


def data_drift(df):
    """df = clean bars up to as_of. Returns (detected, details)."""
    if len(df) < MIN_REF + WINDOW:
        return False, {"result": "SKIPPED_INSUFFICIENT", "n": len(df), "threshold": KS_THRESHOLD, "window": WINDOW}
    stats = {}
    for k, s in _series(df).items():
        s = s.dropna()
        stats[k] = float(ks_2samp(s.iloc[-WINDOW - REF_MAX:-WINDOW], s.iloc[-WINDOW:]).statistic)
    worst = max(stats, key=lambda k: stats[k] / KS_THRESHOLD[k])
    return stats[worst] > KS_THRESHOLD[worst], {"statistic": stats[worst], "feature": worst, "per_feature": stats,
                                                 "threshold": KS_THRESHOLD[worst], "window": WINDOW}


def performance_drift(matured, prior=None):
    """matured = [(p_up, label), ...] oldest first. prior = labels that came BEFORE the window (known at the time).
    Flags when the model is clearly worse than the causal baseline over the last BRIER_WINDOW matured predictions.
    (An earlier version used the window's own UP fraction as baseline - a hindsight baseline - and false-alarmed on 8% of normal windows.)"""
    if len(matured) < BRIER_WINDOW:
        return False, {"result": "SKIPPED_INSUFFICIENT", "n": len(matured), "needed": BRIER_WINDOW}
    win = matured[-BRIER_WINDOW:]
    if prior is None:                                     # fall back to the matured history before the window
        prior = [y for _, y in matured[:-BRIER_WINDOW]]
    prior = list(prior)[-BASE_LABELS:]
    if len(prior) < 20:
        return False, {"result": "SKIPPED_NO_BASELINE", "n_prior": len(prior)}
    p, y = (np.array(x, dtype=float) for x in zip(*[(w[0], w[1]) for w in win]))
    b = float(np.clip(np.mean(prior), 0.05, 0.95))
    brier, base = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    return brier > base + BRIER_MARGIN, {"statistic": brier, "baseline": base, "threshold": base + BRIER_MARGIN,
                                          "window": BRIER_WINDOW, "baseline_p": b, "n_prior": len(prior)}
