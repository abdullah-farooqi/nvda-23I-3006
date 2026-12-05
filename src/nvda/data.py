import hashlib, json, math
import pandas as pd

COLS = ["date", "open", "high", "low", "close", "volume"]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def bar_ok(b):
    """Return None if bar is valid, else a reason string."""
    try:
        if not isinstance(b.get("date"), str) or pd.isna(pd.to_datetime(b["date"], format="%Y-%m-%d", errors="coerce")):
            return "bad_date"
        if not all(_num(b.get(k)) for k in COLS[1:]):
            return "non_numeric"
        o, h, l, c, v = (b[k] for k in COLS[1:])
    except Exception:
        return "malformed"
    if min(o, h, l, c) <= 0:
        return "non_positive_price"
    if not (l <= o <= h and l <= c <= h):
        return "ohlc_inconsistent"
    if v < 0 or v != int(v):
        return "bad_volume"
    return None


def validate_bars(bars):
    """Return (clean_df, issues). Invalid rows and every copy of a duplicated date are dropped,
    never repaired. issues: list of (date, reason)."""
    issues, seen = [], {}
    for b in bars:
        seen[b.get("date")] = seen.get(b.get("date"), 0) + 1
    good = []
    for b in bars:
        r = bar_ok(b) or ("duplicate_date" if seen[b.get("date")] > 1 else None)
        if r:
            issues.append((b.get("date"), r))
        else:
            good.append({k: b[k] for k in COLS})
    df = pd.DataFrame(good, columns=COLS)
    df["volume"] = df["volume"].astype("int64")
    return df.sort_values("date").reset_index(drop=True), issues


def load_csv(path):
    df, issues = validate_bars(pd.read_csv(path).to_dict("records"))
    return df, issues


def canonical_sha256(bars):
    """Reference serialization from the spec; bars = raw received list of dicts."""
    s = json.dumps(sorted(bars, key=lambda b: str(b.get("date"))), sort_keys=True,
                   separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
