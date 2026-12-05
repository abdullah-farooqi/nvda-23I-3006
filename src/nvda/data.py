"""Data filtering: every received bar is checked; bad rows are dropped (never repaired); suspicious-but-valid
patterns are reported as warnings. Nothing here raises on hostile input."""
import hashlib, json, math, re
from datetime import datetime

import pandas as pd

COLS = ["date", "open", "high", "low", "close", "volume"]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")      # strict ISO: rejects 2025-3-6, 20250306, timestamps
MAX_PRICE = 1e6            # USD/share; far above any NVDA price, below float trouble
MAX_VOLUME = 10 ** 12      # shares/session; int64-safe, far above real volume
JUMP_LOG = 0.35            # |log return| between consecutive valid bars flagged (~42%; NVDA's worst day is ~0.26)
GAP_DAYS = 10              # calendar-day gap flagged (long holidays are <= 5)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _date_ok(d):
    if not isinstance(d, str) or not DATE_RE.match(d):
        return False
    try:
        datetime.strptime(d, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def bar_ok(b, as_of=None):
    """Return None if the bar is valid, else a reason string."""
    if not isinstance(b, dict):
        return "malformed"
    if not _date_ok(b.get("date")):
        return "bad_date"
    if as_of and b["date"] > as_of:
        return "future_date"                      # would leak information beyond the event
    try:
        if not all(_num(b.get(k)) for k in COLS[1:]):
            return "non_numeric"
        o, h, l, c, v = (b[k] for k in COLS[1:])
    except (OverflowError, TypeError):            # e.g. int too large for float
        return "non_numeric"
    if min(o, h, l, c) <= 0 or max(o, h, l, c) > MAX_PRICE:
        return "price_out_of_range"
    if not (l <= o <= h and l <= c <= h):
        return "ohlc_inconsistent"
    if v < 0 or v != int(v) or v > MAX_VOLUME:
        return "bad_volume"
    return None


def validate_bars(bars, as_of=None):
    """Return (clean_df, issues). issues = [(date_or_None, reason)]. A date seen more than once loses ALL copies
    (we cannot know which is right). Rows dated after as_of are dropped. Not a list -> everything invalid."""
    if not isinstance(bars, list):
        return pd.DataFrame({c: [] for c in COLS}), [(None, "bars_not_a_list")]
    count = {}
    for b in bars:
        d = b.get("date") if isinstance(b, dict) else None
        if isinstance(d, str):
            count[d] = count.get(d, 0) + 1
    issues, good = [], []
    for b in bars:
        r = bar_ok(b, as_of)
        d = b.get("date") if isinstance(b, dict) and isinstance(b.get("date"), str) else None
        if r is None and count[d] > 1:
            r = "duplicate_date"
        if r:
            issues.append((d, r))
        else:
            good.append({k: b[k] for k in COLS})
    df = pd.DataFrame(good, columns=COLS)
    df["volume"] = df["volume"].astype("int64")
    for c in COLS[1:-1]:
        df[c] = df[c].astype(float)
    return df.sort_values("date").reset_index(drop=True), issues


def data_warnings(df):
    """Valid-but-suspicious patterns (kept, reported): single-day jumps that may be an unadjusted split,
    and long calendar gaps that may mean missing sessions."""
    out = []
    if len(df) < 2:
        return out
    r = (df["close"].apply(math.log)).diff()
    for i in r.index[r.abs() > JUMP_LOG]:
        out.append((df["date"][i], "large_jump"))
    gaps = pd.to_datetime(df["date"]).diff().dt.days
    for i in gaps.index[gaps > GAP_DAYS]:
        out.append((df["date"][i], "long_gap"))
    return out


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
