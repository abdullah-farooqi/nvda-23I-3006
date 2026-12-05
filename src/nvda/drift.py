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
BRIER_WINDOW = 20    # matured predictions
BRIER_MARGIN = 0.03  # model Brier must exceed baseline Brier by this to flag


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


def performance_drift(matured):
    """matured = list of (p_up, label). Compare model Brier vs the constant-0.5-free baseline: UP fraction in window."""
    if len(matured) < BRIER_WINDOW:
        return False, {"result": "SKIPPED_INSUFFICIENT", "n": len(matured), "needed": BRIER_WINDOW}
    p, y = (np.array(x, dtype=float) for x in zip(*matured[-BRIER_WINDOW:]))
    brier, base = float(np.mean((p - y) ** 2)), float(np.mean((np.clip(y.mean(), .05, .95) - y) ** 2))
    return brier > base + BRIER_MARGIN, {"statistic": brier, "baseline": base, "threshold": base + BRIER_MARGIN,
                                          "window": BRIER_WINDOW}
