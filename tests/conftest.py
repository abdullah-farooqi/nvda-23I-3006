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


@pytest.fixture(autouse=True, scope="session")
def _shared_mlflow(tmp_path_factory):
    """One sqlite tracking store for the whole run (creating tables per test is slow)."""
    import os
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path_factory.mktemp('mlf')}/m.db")


@pytest.fixture
def rig(tmp_path):
    """(make_agent, mock, evidence_dir): replay agent over a mock market, 700 dev rows, events start at row 700."""
    from mock_market import Mock
    from nvda.agent import Agent
    full = synth(900)
    full.iloc[:700].to_csv(tmp_path / "dev.csv", index=False)
    mock = Mock(full, 700)

    def mk(**kw):
        return Agent("22I-0123", "replay", str(tmp_path / "dev.csv"), tmp_path / "ev", mock, "s1", sleep=lambda s: None,
                     sync_retrain=True, **kw)
    return mk, mock, tmp_path / "ev"
