"""Data filtration: every hostile/malformed shape is dropped with a reason and never raises."""
import copy, math, random
import numpy as np, pytest
from nvda import data

GOOD = dict(date="2025-03-06", open=120.0, high=124.0, low=119.0, close=123.0, volume=210000000)


def one(**kw):
    return dict(GOOD, **kw)


@pytest.mark.parametrize("bar,reason", [
    (one(close=None), "non_numeric"),
    (one(open="120"), "non_numeric"),
    (one(close=float("nan")), "non_numeric"),
    (one(close=float("inf")), "non_numeric"),
    (one(close=True), "non_numeric"),
    (one(volume=10 ** 400), "non_numeric"),
    (one(open=0.0, low=0.0), "price_out_of_range"),
    (one(low=-1.0), "price_out_of_range"),
    (one(high=1e300, open=1e300, close=1e300, low=1e299), "price_out_of_range"),
    (one(high=118.0), "ohlc_inconsistent"),           # high below low
    (one(close=130.0), "ohlc_inconsistent"),          # close above high
    (one(open=118.0), "ohlc_inconsistent"),           # open below low
    (one(volume=-1), "bad_volume"),
    (one(volume=1.5), "bad_volume"),
    (one(volume=1e30), "bad_volume"),
    (one(date="2025-3-6"), "bad_date"),
    (one(date="20250306"), "bad_date"),
    (one(date="2025-02-30"), "bad_date"),
    (one(date="2025-03-06T00:00:00Z"), "bad_date"),
    (one(date=None), "bad_date"),
    (one(date=20250306), "bad_date"),
    (one(date=["x"]), "bad_date"),
    ({"date": "2025-03-06"}, "non_numeric"),
    (None, "malformed"),
    ("row", "malformed"),
    (5, "malformed"),
])
def test_each_bad_shape_rejected_with_reason(bar, reason):
    df, issues = data.validate_bars([bar])
    assert df.empty and [r for _, r in issues] == [reason]


def test_valid_edge_cases_accepted():
    for b in (one(volume=0), one(volume=5.0), one(open=119.0, close=119.0), one(high=123.0, close=123.0, open=123.0),
              one(open=1, high=1, low=1, close=1)):                    # ints, flat bar, zero volume
        df, issues = data.validate_bars([b])
        assert len(df) == 1 and not issues, b


def test_future_dated_rows_dropped_when_as_of_given():
    rows = [one(date="2025-03-05"), one(date="2025-03-06"), one(date="2025-03-07")]
    df, issues = data.validate_bars(rows, as_of="2025-03-06")
    assert list(df["date"]) == ["2025-03-05", "2025-03-06"] and issues == [("2025-03-07", "future_date")]


def test_duplicates_lose_all_copies_even_if_identical():
    rows = [one(date="2025-03-05"), one(date="2025-03-06"), one(date="2025-03-06")]
    df, issues = data.validate_bars(rows)
    assert list(df["date"]) == ["2025-03-05"] and [r for _, r in issues] == ["duplicate_date"] * 2


def test_duplicate_with_one_invalid_copy_still_flags_valid_copy():
    rows = [one(), one(close=None)]
    df, issues = data.validate_bars(rows)
    assert df.empty and sorted(r for _, r in issues) == ["duplicate_date", "non_numeric"]


def test_unsorted_input_sorted_output_and_dtypes():
    rows = [one(date="2025-03-07"), one(date="2025-03-05"), one(date="2025-03-06")]
    df, _ = data.validate_bars(rows)
    assert list(df["date"]) == sorted(df["date"]) and str(df["volume"].dtype) == "int64" and str(df["close"].dtype) == "float64"


@pytest.mark.parametrize("bad", [None, {}, "abc", 5, {"bars": []}])
def test_non_list_input(bad):
    df, issues = data.validate_bars(bad)
    assert df.empty and issues == [(None, "bars_not_a_list")]


def test_empty_list():
    df, issues = data.validate_bars([])
    assert df.empty and issues == [] and list(df.columns) == data.COLS


def test_input_not_mutated():
    rows = [one(), one(date="2025-03-07", close=None)]
    snap = copy.deepcopy(rows)
    data.validate_bars(rows)
    assert rows == snap


def _junk(rng):
    vals = [None, True, False, 0, -1, 1, 2.5, 1e300, -1e300, float("nan"), float("inf"), 10 ** 30, "", "abc", "2025-03-06",
            "2025-13-40", [], {}, [1], {"a": 1}, b"x"]
    d = rng.choice(["2025-03-0%d" % rng.randint(1, 9), *vals])
    if rng.random() < 0.3:
        return rng.choice(vals)
    row = {"date": d, **{k: rng.choice([100.0, 101.5, 99.0, *vals]) for k in ("open", "high", "low", "close", "volume")}}
    for k in list(row):
        if rng.random() < 0.05:
            del row[k]
    return row


def test_fuzz_never_raises_and_output_invariants_hold():
    rng = random.Random(1234)
    for _ in range(400):
        rows = [_junk(rng) for _ in range(rng.randint(0, 12))]
        df, issues = data.validate_bars(rows, as_of=rng.choice([None, "2025-03-05"]))
        assert df["date"].is_unique and df["date"].is_monotonic_increasing
        assert len(df) + len(issues) == len(rows)
        if len(df):
            assert (df[["open", "high", "low", "close"]] > 0).all().all() and (df["volume"] >= 0).all()
            assert (df["low"] <= df[["open", "close"]].min(axis=1)).all() and (df["high"] >= df[["open", "close"]].max(axis=1)).all()
            assert np.isfinite(df[["open", "high", "low", "close"]].values).all()


def test_warnings_flag_jump_and_gap_but_keep_rows():
    rows = [one(date="2025-03-03", open=100, high=101, low=99, close=100),
            one(date="2025-03-04", open=100, high=170, low=99, close=160),        # +47% day
            one(date="2025-03-20", open=160, high=161, low=159, close=160)]     # 16-day gap
    df, issues = data.validate_bars(rows)
    w = dict((d, r) for d, r in data.data_warnings(df))
    assert len(df) == 3 and not issues and w == {"2025-03-04": "large_jump", "2025-03-20": "long_gap"}


def test_warnings_quiet_on_normal_series(df):
    assert data.data_warnings(df) == [] and data.data_warnings(df.iloc[:1]) == []


def test_real_nvda_csv_is_clean():
    import pathlib
    p = pathlib.Path(__import__("os").getenv("DATASET_PATH") or pathlib.Path(__file__).parent.parent / "data" / "nvda.csv")
    try:
        p = pathlib.Path(__import__("nvda.dataset", fromlist=["resolve"]).resolve(p, pathlib.Path(__file__).parent.parent / "dvcstore"))
    except SystemExit:
        pytest.skip("dataset not present and not restorable from dvcstore")
    d, issues = data.load_csv(p)
    assert issues == [] and data.data_warnings(d) == [] and len(d) > 1000


def test_canonical_hash_spec_reference_and_properties(df):
    import hashlib, json
    rows = df.iloc[:5].to_dict("records")
    ref = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    assert data.canonical_sha256(rows) == ref == data.canonical_sha256(rows[::-1])
    assert data.canonical_sha256(rows) != data.canonical_sha256(rows[:4])
    with pytest.raises(ValueError):
        data.canonical_sha256([dict(rows[0], close=float("nan"))])           # allow_nan=False per spec
    with pytest.raises(Exception):
        data.canonical_sha256([None])
