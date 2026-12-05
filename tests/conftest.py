import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
import numpy as np, pandas as pd, pytest


def synth(n=800, seed=0, drift=0.0, vol=0.02, start="2018-01-02"):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n)
    c = 50 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.01, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({"date": pd.bdate_range(start, periods=n).strftime("%Y-%m-%d"), "open": o, "high": h,
                         "low": l, "close": c, "volume": rng.integers(1e6, 5e6, n)})


@pytest.fixture
def df():
    return synth()
