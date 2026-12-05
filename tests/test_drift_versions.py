"""Labelled dataset versions (scripts/drift_versions.py): every version must behave exactly as documented."""
import hashlib, pathlib, sys
import pytest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import drift_versions as dv
from nvda import data
from nvda.dataset import resolve


@pytest.fixture(scope="module")
def built():
    base, _ = data.load_csv(resolve(ROOT / "data" / "nvda.csv", ROOT / "dvcstore"))
    base = base.reset_index(drop=True)
    versions, start, cp = dv.build(base)
    return base, versions, start, cp


@pytest.mark.parametrize("name", list(dv.VARIANTS))
def test_version_behaves_as_documented(built, name):
    base, versions, start, cp = built
    _, expect, _ = dv.VARIANTS[name]
    r = dv.detect(versions[name], start, cp)
    assert r["detected"] == expect, r
    assert r["alarms_before_change"] == 0, r                   # never alarms on the clean stretch before the change


def test_malformed_rows_are_quality_failures_not_drift(built):
    base, versions, start, cp = built
    r = dv.detect(versions["v09_dirty_rows"], start, cp)
    assert r["rows_rejected"] >= 12 and not r["detected"]


def test_unadjusted_jump_is_a_warning_not_drift(built):
    base, versions, start, cp = built
    r = dv.detect(versions["v08_price_level_x2_jump"], start, cp)
    assert r["warnings"] >= 1 and not r["detected"]


def test_versions_are_deterministic(built):
    base, versions, start, cp = built
    again, _, _ = dv.build(base)
    for n in versions:
        assert versions[n].to_csv(index=False) == again[n].to_csv(index=False), n


def test_ohlc_stays_valid_after_repricing(built):
    base, versions, start, cp = built
    for n in ("v04_volatility_x3", "v06_bull_drift_+3pct", "v05_quiet_regime_x0.3"):
        _, issues = data.validate_bars(versions[n].to_dict("records"))
        assert issues == [], (n, issues[:2])
