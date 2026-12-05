import numpy as np
import pandas as pd

FEATURES = ["r1", "r2", "r3", "r5", "r10", "r20", "vol10", "vol20", "rng", "gap", "dv", "dv20"]


def make_features(df):
    """Features at row t use rows <= t only. 'label' at t = close[t+1] > close[t] (NaN on last row)."""
    c, v = df["close"], df["volume"].astype(float)
    r = np.log(c).diff()
    f = pd.DataFrame({"date": df["date"]})
    for k in (1, 2, 3, 5, 10, 20):
        f[f"r{k}"] = np.log(c).diff(k)
    f["vol10"], f["vol20"] = r.rolling(10).std(), r.rolling(20).std()
    f["rng"] = (df["high"] - df["low"]) / c
    f["gap"] = np.log(df["open"] / c.shift(1))
    lv = np.log1p(v)
    f["dv"] = lv.diff()
    f["dv20"] = lv - lv.rolling(20).mean()
    nxt = c.shift(-1)
    f["label"] = (nxt > c).astype(float).where(nxt.notna())
    return f
