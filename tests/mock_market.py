"""In-memory mock of the instructor contract: replays rows of a DataFrame one event at a time."""
class Mock:
    def __init__(self, full, start, sid="s1"):
        self.full, self.i, self.sid, self.phase = full, start, sid, "OPEN"
        self.preds, self.events, self.fail_next, self.corrupt = {}, [], [], {}
        self.evid_fail, self.drop_last, self.bars_calls, self.mismatch, self.mutate = [], False, 0, False, None

    @property
    def eid(self):
        return f"evt-{self.i:04d}"

    def advance(self):
        self.i += 1

    def session(self):
        if self.phase == "FINISHED":
            return 200, {"session_id": self.sid, "phase": "FINISHED", "as_of": self.full.date.iloc[self.i], "event_id": None,
                         "next_session": None, "deadline_utc": None, "poll_seconds": 5}, {}
        return 200, {"session_id": self.sid, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                     "as_of": self.full.date.iloc[self.i], "next_session": self.full.date.iloc[self.i + 1], "event_id": self.eid,
                     "deadline_utc": "2999-01-01T00:00:00Z", "poll_seconds": 5}, {}

    def bars(self, limit):
        self.bars_calls += 1
        rows = self.full.iloc[: self.i + 1].tail(limit).to_dict("records")
        if self.drop_last:
            rows = rows[:-1]                      # snapshot silently stops one session early
        for k, f in self.corrupt.items():
            if k < len(rows):
                f(rows[k])
        if self.mutate:
            rows = self.mutate(rows)
        eid = "evt-OTHER" if self.mismatch else self.eid
        return 200, {"session_id": self.sid, "event_id": eid, "as_of": self.full.date.iloc[self.i], "bars": rows}, {}

    def post_prediction(self, p):
        if self.fail_next:
            return self.fail_next.pop(0), {"error_code": "X"}, {"retry-after": "0"}
        old = self.preds.get(p["event_id"])
        if old is None:
            self.preds[p["event_id"]] = (p, {"receipt_id": "r" + p["event_id"], "accepted_at": "t", "status": "ACCEPTED"})
            return 201, self.preds[p["event_id"]][1], {}
        return (200, old[1], {}) if old[0] == p else (409, {"error_code": "CONFLICT"}, {})

    def post_event(self, e):
        if self.evid_fail:
            return self.evid_fail.pop(0), {"error_code": "X"}, {}
        self.events.append(e)
        return 201, {"receipt_id": e["evidence_id"], "status": "ACCEPTED"}, {}
