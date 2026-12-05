"""Walk-forward backtest of the production model code on the real data (retrain every STEP rows, expanding window).
Writes evidence/verification/backtest.json. Run: PYTHONPATH=src python scripts/backtest.py"""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from nvda import data, drift, features, model

df, _ = data.load_csv("data/nvda.csv")
f = features.make_features(df)
START, STEP = 500, 20
P, Y, D = [], [], []
for t0 in range(START, len(df) - 1, STEP):
    m, _ = model.train(df.iloc[: t0 + 1])                     # only rows <= t0 (labels up to t0)
    for t in range(t0, min(t0 + STEP, len(df) - 1)):          # predict t using the model trained at t0 (past only)
        row = f.iloc[[t]]
        P.append(float(m.predict_proba(row[features.FEATURES].values)[0, 1])); Y.append(int(f["label"].iloc[t])); D.append(df["date"].iloc[t])
P, Y = np.array(P), np.array(Y)
base = np.array([model.baseline_p(list(Y[max(0, i - 60):i])) if i else 0.5 for i in range(len(Y))])   # causal 60-label baseline
br = lambda p: float(np.mean((p - Y) ** 2))
up, dn = Y == 1, Y == 0
bins = np.linspace(P.min(), P.max(), 6)
cal = [{"p_range": [round(float(a), 3), round(float(b), 3)], "n": int(((P >= a) & (P <= b)).sum()),
        "mean_pred": round(float(P[(P >= a) & (P <= b)].mean()), 3), "actual_up": round(float(Y[(P >= a) & (P <= b)].mean()), 3)}
       for a, b in zip(bins[:-1], bins[1:]) if ((P >= a) & (P <= b)).sum()]
pred = (P > 0.5).astype(int)
out = {"n": len(Y), "period": [D[0], D[-1]], "actual_up_rate": round(float(Y.mean()), 3),
       "model": {"brier": round(br(P), 4), "accuracy": round(float((pred == Y).mean()), 3),
                 "balanced_accuracy": round(float((np.mean(pred[up] == 1) + np.mean(pred[dn] == 0)) / 2), 3),
                 "pred_up_rate": round(float(pred.mean()), 3), "p_min": round(float(P.min()), 3), "p_max": round(float(P.max()), 3), "p_std": round(float(P.std()), 4)},
       "causal_60_baseline": {"brier": round(br(base), 4), "accuracy": round(float(((base > .5).astype(int) == Y).mean()), 3)},
       "always_0.5": {"brier": round(br(np.full(len(Y), .5)), 4)},
       "always_up": {"accuracy": round(float(Y.mean()), 3)},
       "skill_score_vs_baseline": round(1 - br(P) / br(base), 4),
       "calibration": cal,
       "by_year": {y: {"n": int(m_.sum()), "brier": round(float(np.mean((P[m_] - Y[m_]) ** 2)), 4), "base_brier": round(float(np.mean((base[m_] - Y[m_]) ** 2)), 4), "up": round(float(Y[m_].mean()), 3)}
                   for y in sorted({d[:4] for d in D}) for m_ in [np.array([d[:4] == y for d in D])]}}
# performance-drift false alarms on NORMAL data: slide the 20-prediction window the agent uses
matured = list(zip(P, Y))
alarms = sum(drift.performance_drift(matured[:i])[0] for i in range(drift.BRIER_WINDOW, len(matured)))
out["performance_drift_false_alarm_rate"] = round(alarms / (len(matured) - drift.BRIER_WINDOW), 3)
json.dump(out, open("evidence/verification/backtest.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("calibration", "by_year")}, indent=1))
print("calibration:"); [print(" ", c) for c in cal]
print("by_year:"); [print(" ", y, v) for y, v in out["by_year"].items()]
