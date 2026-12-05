"""Operational agent. Policy per OPEN event: fetch -> validate -> drift -> (retrain request) -> predict -> persist -> submit.
Every step is a tool call recorded to agent_events.jsonl (and queued to the central evidence endpoint in replay)."""
import json, math, os, re, threading, time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, drift, metrics as M, model as ML


FLUSH_PER_TICK = 3
MAX_ATTEMPTS = 60    # submit attempts per event (about a minute of 1s retries)
RETRAIN_EVERY = 20   # events: retry retraining while a drift alert stays active (e.g. after a rejection)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(o):
    """JSON-safe copy: non-finite floats -> None, numpy scalars -> python, unknown types -> str. Evidence must never raise."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except Exception:
            return str(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o if o is None or isinstance(o, (str, int, float, bool)) else str(o)


def jl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


class Agent:
    def __init__(self, roll_no, mode, dataset, evidence, client=None, session_id="", bars_limit=750, poll=5,
                 sync_retrain=False, sleep=time.sleep):
        self.roll, self.mode, self.client, self.bars_limit, self.poll = roll_no, mode, client, bars_limit, poll
        self.sync_retrain, self.sleep = sync_retrain, sleep
        self.ev = Path(evidence)
        for d in ("snapshots", "models"):
            (self.ev / d).mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.sf = self.ev / "state.json"
        self.s = json.loads(self.sf.read_text()) if self.sf.exists() else {
            "accepted": {}, "unmatured": {}, "matured": [], "model": None, "drift_active": False, "retrain_pending": None,
            "outbox": [], "seq": 0, "last_event_id": None, "state": "STARTING", "last_action": None,
            "last_receipt_id": None, "drift_detected": False, "latest": None, "session_id": session_id, "data_sha": None, "failed": {}}
        self.s.setdefault("failed", {})
        self.session_id = session_id or self.s.get("session_id", "")
        self.hist, boot_issues = data.load_csv(dataset)
        hp = self.ev / "history.csv"
        if hp.exists():
            self.hist = pd.read_csv(hp)
        self.dataset = dataset
        self.model = None
        self.cur_event = None
        self.cur_sha = None
        self.training = False
        self._boot_model()
        if boot_issues:
            M.VALID_FAIL.inc(len(boot_issues))
            self.emit("VALIDATE", "DATASET_ROWS_DROPPED", {"n_issues": len(boot_issues), "issues": boot_issues[:20], "source": "dataset"})

    # ---------- persistence / evidence ----------
    def save(self):
        with self.lock:
            tmp = self.sf.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.s, allow_nan=False))
            os.replace(tmp, self.sf)

    def emit(self, action, outcome, details, event_id="__cur__", model_version="__cur__"):
        """Local trace + queue for central evidence. Never blocks the submit path.
        event_id defaults to the event being processed/triggering (None only for session-level actions)."""
        with self.lock:
            if event_id == "__cur__":
                event_id = self.cur_event
            mv = (self.s["model"] or {}).get("version") if model_version == "__cur__" else model_version
            self.s["seq"] += 1
            eid = f"{event_id or 'session'}-{action.lower()}-{self.s['seq']}"[:128]
            env = {"schema_version": "1.0", "roll_no": self.roll, "session_id": self.session_id, "event_id": event_id,
                   "evidence_id": eid, "timestamp_utc": now(), "action": action, "outcome": outcome,
                   "model_version": mv, "details": jsonable(details)}
            jl(self.ev / "agent_events.jsonl", env)
            self.s["last_action"] = action
            if self.mode == "replay":
                self.s["outbox"].append(env)
            self.save()
            return eid

    def flush_evidence(self):
        if self.mode != "replay":
            return
        for env in list(self.s["outbox"])[:FLUSH_PER_TICK]:    # cap: a slow evidence API must not delay the next event
            st, body, hd = self.client.post_event(env)
            jl(self.ev / "agent_receipts.jsonl", {"timestamp_utc": now(), "payload": env, "http_status": st,
                                                    "receipt": body if st in (200, 201) else None,
                                                    "error": None if st in (200, 201) else str(body)})
            if st in (200, 201) or st in (401, 403, 409, 413, 422):   # terminal: don't retry forever
                self.s["outbox"].remove(env)
            else:
                M.EVIDENCE_FAIL.inc()
                break
        self.save()

    # ---------- model lifecycle ----------
    def _boot_model(self):
        m = self.s["model"]
        if m and (self.ev / m["path"]).exists():
            self.model = ML.load(self.ev / m["path"])
        else:
            self.s["model"] = None
            self.retrain("initial", initial=True)
        if self.s["model"]:
            M.MODEL_INFO.labels(self.s["model"]["version"]).set(1)

    def retrain(self, trigger, initial=False):
        """Train candidate, gate against incumbent, promote or reject. Records every step."""
        with self.lock:
            if self.training:
                return False
            self.training = True
            df = self.hist.copy()
        try:
            return self._retrain(df, trigger, initial or self.model is None)
        finally:
            self.training = False

    def _retrain(self, df, trigger, initial):
        inc = self.model
        try:
            cand, info = ML.train(df)
        except ValueError as e:
            M.RETRAIN.labels("failed").inc()
            self.emit("TRAIN", "BLOCKED", {"trigger": trigger, "reason": str(e), "rows": len(df)})
            with self.lock:
                self.s["retrain_pending"] = trigger      # resume automatically when more data arrives
                self.save()
            return False
        ev_model = info.pop("eval_model")      # fitted WITHOUT the holdout: honest gate input
        h = (info.pop("holdout_X"), info.pop("holdout_y"), info.pop("prior_y"))
        dsha = data.canonical_sha256(df.to_dict("records"))
        run_id = self._mlflow(info, dsha, trigger)
        self.emit("TRAIN", "OK", {"trigger": trigger, "data_sha256": dsha, "label_cutoff": info["trained_through"],
                                  "rows": len(df), "mlflow_run_id": run_id, "metrics": {k: info[k] for k in ("brier", "baseline_brier", "accuracy", "n")}})
        ok, gd = ML.gate(ev_model, None if initial else inc, h, initial)
        self.emit("QUALITY_CHECK", "PASS" if ok else "FAIL", {**gd, "trigger": trigger, "incumbent": (self.s["model"] or {}).get("version")})
        if not ok:
            M.RETRAIN.labels("rejected").inc()
            self.emit("REJECT", "KEPT_INCUMBENT", {"candidate_brier": gd["candidate_brier"], "reason": "quality gate failed"})
            with self.lock:
                self.s["retrain_pending"] = None
                self.save()
            return False
        n = 1 + len(list((self.ev / "models").glob("*.joblib")))
        ver = f"nvda-v{n}"
        path = str(self.ev / "models" / f"{ver}.joblib")
        sha = ML.save(cand, path)
        old = self.s["model"]
        with self.lock:
            self.model = cand
            self.s["model"] = {"version": ver, "path": f"models/{ver}.joblib", "sha256": sha, "trained_through": info["trained_through"],
                               "mlflow_run_id": run_id, "data_sha256": dsha, "metrics": {k: info[k] for k in ("brier", "baseline_brier", "accuracy", "n")}}
            self.s["retrain_pending"] = None
            self.save()
        self._tag_promoted(run_id, path, ver)
        (self.ev / "model_manifest.json").write_text(json.dumps(self.s["model"], indent=2))
        M.RETRAIN.labels("promoted").inc()
        M.MODEL_INFO.labels(ver).set(1)
        if old:
            M.MODEL_INFO.labels(old["version"]).set(0)
        self.emit("PROMOTE", "SERVING", {"old_version": old and old["version"], "old_sha256": old and old["sha256"],
                                          "new_version": ver, "new_sha256": sha, "serving": True}, model_version=ver)
        return True

    def _dvc_md5(self):
        p = Path(self.dataset + ".dvc")
        m = re.search(r"md5:\s*(\w+)", p.read_text()) if p.exists() else None
        return m.group(1) if m else None

    def _tag_promoted(self, run_id, path, ver):
        if not run_id:
            return
        try:
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{self.ev}/mlflow.db"))
            c = mlflow.MlflowClient()
            c.set_tag(run_id, "promoted", "true")
            c.set_tag(run_id, "model_version", ver)
            c.log_artifact(run_id, path)
        except Exception as e:
            self.emit("ERROR", "MLFLOW_TAG_FAILED", {"error": str(e)[:200]})

    def _mlflow(self, info, dsha, trigger):
        try:
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{self.ev}/mlflow.db"))
            if mlflow.get_experiment_by_name("nvda") is None:      # artifacts on the persistent evidence volume, not the container's cwd
                mlflow.create_experiment("nvda", artifact_location=(self.ev / "mlartifacts").resolve().as_uri())
            mlflow.set_experiment("nvda")
            with mlflow.start_run(run_name=trigger) as r:
                mlflow.log_params({"model": "logistic_regression", "C": ML.C, "trigger": trigger, "data_sha256": dsha,
                                   "trained_through": info["trained_through"], "dvc_md5": self._dvc_md5()})
                mlflow.log_metrics({k: info[k] for k in ("brier", "baseline_brier", "accuracy", "logloss")})
                return r.info.run_id
        except Exception as e:   # tracking must never break serving
            self.emit("ERROR", "MLFLOW_FAILED", {"error": str(e)[:200]})
            return None

    def _request_retrain(self, trigger_id):
        self.emit("RETRAIN_REQUESTED", "STARTED", {"trigger_evidence_id": trigger_id, "data_version": self.s["data_sha"]})
        if self.sync_retrain:
            self.retrain(trigger_id)
        else:
            threading.Thread(target=self.retrain, args=(trigger_id,), daemon=True).start()

    def _restated(self, clean):
        """Dates the snapshot reports with different OHLCV values than our stored valid copy (a server-side revision)."""
        cols = ["open", "high", "low", "close", "volume"]
        m = self.hist.merge(clean, on="date", suffixes=("", "_n"))
        if m.empty:
            return []
        diff = pd.Series(False, index=m.index)
        for c in cols:
            diff |= ~np.isclose(m[c], m[c + "_n"], rtol=1e-9, atol=0)
        return m.loc[diff, "date"].tolist()

    # ---------- labels ----------
    def _mature(self):
        c = self.hist.set_index("date")["close"]
        dates = list(c.index)
        for asof, (p, target) in list(self.s["unmatured"].items()):
            if target in c.index and asof in c.index:
                nxt = dates[dates.index(asof) + 1] if dates.index(asof) + 1 < len(dates) else None
                if nxt == target:
                    self.s["matured"].append([p, int(c[target] > c[asof]), asof])
                    del self.s["unmatured"][asof]
        if self.s["matured"]:
            w = self.s["matured"][-drift.BRIER_WINDOW:]
            M.BRIER.set(sum((x[0] - x[1]) ** 2 for x in w) / len(w))

    def _labels_before_window(self):
        """Labels known BEFORE the performance-drift window starts (for the causal baseline); None if unknown."""
        m = self.s["matured"]
        if len(m) < drift.BRIER_WINDOW or len(m[-drift.BRIER_WINDOW]) < 3:
            return None
        start = m[-drift.BRIER_WINDOW][2]
        c = self.hist["close"].reset_index(drop=True)
        lab = (c.shift(-1) > c)[c.shift(-1).notna()]
        dates = self.hist["date"].reset_index(drop=True)
        return [int(v) for v in lab[dates[lab.index] < start]]

    # ---------- main per-event pipeline ----------
    def process_event(self, sess):
        t0 = time.time()
        eid, asof = sess["event_id"], sess["as_of"]
        self.cur_event, self.cur_sha = eid, None
        st, body, _ = self.client.bars(self.bars_limit)
        if st != 200 or not isinstance(body, dict):
            return False
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (sess["session_id"], eid, asof):
            return False                         # event changed mid-flight: discard, re-poll
        raw = body.get("bars")
        (self.ev / "snapshots" / f"{eid}.json").write_text(json.dumps(body, allow_nan=False, default=str))
        self.emit("FETCH", "OK", {"rows": len(raw) if isinstance(raw, list) else None, "snapshot": f"snapshots/{eid}.json"}, eid)
        try:
            dsha = data.canonical_sha256(raw)
        except Exception:
            dsha = None
        self.cur_sha = dsha
        clean, issues = data.validate_bars(raw, as_of=asof)
        prev_last = self.hist["date"].iloc[-1] if len(self.hist) else ""
        warns = [w for w in data.data_warnings(clean) if w[0] > prev_last]       # only NEW jumps/gaps, not the same old one every event
        restated = self._restated(clean)
        stale = dsha is None or clean.empty or clean["date"].iloc[-1] != asof
        if stale and not issues:
            issues = [(None, "missing_as_of_bar")]      # valid-looking snapshot without the event's bar is still a data failure
        self.s["data_sha"] = dsha
        if issues:
            M.VALID_FAIL.inc(len(issues))
        if restated:
            M.QUALITY.labels("restated").inc(len(restated))
        if warns:
            M.QUALITY.labels("warning").inc(len(warns))
        vid = self.emit("VALIDATE", "FAIL" if issues else ("RESTATED" if restated else "OK"),
                        {"issues": issues[:20], "n_issues": len(issues), "warnings": warns[:20], "n_warnings": len(warns),
                         "restated_rows": len(restated), "restated_dates": restated[:20]}, eid)
        # spec: data_sha256 may be null only on INVALID_DATA, so an unhashable snapshot is an abstention too
        if stale:
            return self._abstain(sess, "INVALID_DATA", dsha, t0)
        # snapshot is authoritative where it has a valid bar (repairs overwrite); a date it now reports as
        # malformed keeps our earlier valid copy rather than leaving a hole
        merged = pd.concat([self.hist, clean]).drop_duplicates("date", keep="last")
        merged = merged[merged["date"] <= asof]          # nothing dated after the event may reach history or training
        self.hist = merged.sort_values("date").reset_index(drop=True)
        self.hist.to_csv(self.ev / "history.csv", index=False)
        self._mature()
        try:
            det_d, dd = drift.data_drift(self.hist)
            det_p, dp = drift.performance_drift(self.s["matured"], self._labels_before_window())
        except Exception as e:                    # a monitoring bug must not cost us the prediction
            det_d = det_p = False
            dd, dp = {"result": "ERROR", "error": repr(e)[:200]}, {}
            self.emit("ERROR", "DRIFT_CHECK_FAILED", {"error": repr(e)[:200]}, eid)
        detected = det_d or det_p
        M.DRIFT.set(int(detected))
        M.DRIFT_STAT.set(dd.get("statistic", 0))
        did = self.emit("DRIFT_CHECK", "DETECTED" if detected else "CLEAR", {"data": dd, "performance": dp, "detected": detected}, eid)
        new_alert = detected and not self.s["drift_active"]
        self.s["drift_active"], self.s["drift_detected"] = detected, detected
        streak = self.s["drift_streak"] = self.s.get("drift_streak", 0) + 1 if detected else 0
        if new_alert or self.s["retrain_pending"] or (detected and streak % RETRAIN_EVERY == 0):
            self._request_retrain(did)
        elif restated:                            # history we trained on was corrected by the server: retrain on the corrected data
            self._request_retrain(vid)
        # a model that saw data after as_of (replay earlier than the dev CSV) is invalid for this event: replace it first
        with self.lock:
            model, m = self.model, self.s["model"]
        if m and m["trained_through"] > asof:
            self.emit("ERROR", "MODEL_TRAINED_PAST_ASOF", {"trained_through": m["trained_through"], "as_of": asof}, eid)
            self.retrain("leak_guard", initial=True)
            with self.lock:
                model, m = self.model, self.s["model"]
            if not m or m["trained_through"] > asof:
                return self._abstain(sess, "MODEL_UNAVAILABLE", dsha, t0)
        # predict (model and its metadata snapshotted together so a concurrent promotion cannot mix them)
        if model is None:
            return self._abstain(sess, "MODEL_UNAVAILABLE", dsha, t0)
        try:
            p = ML.predict_proba_up(model, self.hist)
            if not math.isfinite(p):
                raise ValueError("non-finite probability")
        except Exception:
            return self._abstain(sess, "INSUFFICIENT_DATA", dsha, t0)
        self.emit("PREDICT", "OK", {"probability_up": p}, eid)
        payload = self._envelope(sess, "PREDICTED", "UP" if p > 0.5 else "DOWN", p, "OK", dsha, m)
        self.s["unmatured"][asof] = [p, sess["next_session"]]
        return self._submit(sess, payload, t0)

    def _envelope(self, sess, status, direction, p, reason, dsha, m=None):
        m = m or self.s["model"] or {}
        return {"schema_version": "1.0", "roll_no": self.roll, "session_id": sess["session_id"], "event_id": sess["event_id"],
                "symbol": "NVDA", "as_of": sess["as_of"], "target_date": sess["next_session"], "status": status,
                "direction": direction, "probability_up": p, "model_version": m.get("version"), "model_sha256": m.get("sha256"),
                "trained_through": m.get("trained_through"), "data_sha256": dsha,
                "drift_detected": bool(self.s["drift_detected"]), "reason_code": reason}

    def _abstain(self, sess, reason, dsha, t0):
        self.emit("ABSTAIN", reason, {"reason_code": reason}, sess["event_id"])
        return self._submit(sess, self._envelope(sess, "ABSTAINED", None, None, reason, dsha), t0)

    def _submit(self, sess, payload, t0):
        eid = sess["event_id"]
        with self.lock:
            self.s.setdefault("pending", {})[eid] = payload     # persist exact envelope BEFORE sending
            self.s["latest"] = payload
            self.save()
        try:
            deadline = datetime.fromisoformat(sess["deadline_utc"].replace("Z", "+00:00")) if sess.get("deadline_utc") else None
        except (ValueError, AttributeError):
            deadline = None
        n = 0
        while n < MAX_ATTEMPTS:                           # bounded even if the server never advertises a deadline
            n += 1
            st, body, hd = self.client.post_prediction(payload)
            ok = st in (200, 201) and isinstance(body, dict) and bool(body.get("receipt_id"))   # no receipt, not accepted
            jl(self.ev / "predictions.jsonl", {"timestamp_utc": now(), "roll_no": self.roll, "session_id": sess["session_id"],
               "event_id": eid, "attempt_no": n, "payload": payload, "http_status": st, "receipt": body if ok else None,
               "error": None if ok else str(body)})
            if ok:
                with self.lock:
                    self.s["accepted"][eid] = {"payload": payload, "receipt": body}
                    self.s["pending"].pop(eid, None)
                    self.s["last_receipt_id"], self.s["last_event_id"] = body.get("receipt_id"), eid
                    self.save()
                M.PRED.labels(payload["status"]).inc()
                M.LATENCY.observe(time.time() - t0)
                self.emit("SUBMIT", "ACCEPTED", {"receipt_id": body.get("receipt_id"), "http_status": st}, eid)
                return True
            M.SUBMIT_FAIL.inc()
            if st in (401, 403, 409, 422):               # config / contract / closed: do not blindly retry
                self._give_up(eid, f"SUBMIT_{st}", {"body": str(body)[:200]})
                return True
            wait = self._retry_wait(hd.get("retry-after")) if st in (429, 503) else 1.0
            if deadline and datetime.now(timezone.utc).timestamp() + wait > deadline.timestamp():
                self._give_up(eid, "SUBMIT_DEADLINE", {"attempts": n})
                return True
            self.sleep(wait)
        self._give_up(eid, "SUBMIT_GAVE_UP", {"attempts": n})
        return True

    @staticmethod
    def _retry_wait(v):
        """Retry-After as seconds or HTTP-date; missing/garbled -> 1s; capped so one header cannot stall the listener."""
        if v is None:
            return 1.0
        try:
            w = float(v)
        except ValueError:
            try:
                w = parsedate_to_datetime(v).timestamp() - time.time()
            except Exception:
                return 1.0
        return min(max(w, 0.0), 30.0)

    def _give_up(self, eid, outcome, details):
        """Terminal failure: stop re-sending this event on every poll tick (blind retries are forbidden)."""
        with self.lock:
            self.s["failed"][eid] = outcome
            self.s.get("pending", {}).pop(eid, None)
            self.save()
        self.emit("ERROR", outcome, details, eid)

    # ---------- listener ----------
    def step(self):
        """One poll tick. Returns the session phase. Holds the lock so the retrain thread never saves mid-mutation."""
        with self.lock:
            return self._step()

    def _step(self):
        if self.s.get("settled") and self.s["settled"] == self.session_id:   # FINISHED handled: only deliver evidence
            self.poll = max(self.poll, 15)
            self.flush_evidence()
            return "FINISHED"
        st, sess, _ = self.client.session()
        if st != 200 or not isinstance(sess, dict) or not sess.get("phase"):
            self.s["state"] = "POLL_ERROR"
            why = f"HTTP_{st}" if st else (sess or {}).get("error", "transport") if isinstance(sess, dict) else "transport"
            if why != self.s.get("poll_err"):              # say why once per change (wrong IP, bad token, server down), not every poll
                self.s["poll_err"] = why
                self.emit("ERROR", "POLL_FAILED", {"reason": why}, None)
            return None
        self.s.pop("poll_err", None)
        if sess.get("session_id"):
            self.session_id = sess["session_id"]          # the server's session is authoritative for predictions and evidence
        ph = sess["phase"]
        self.s["state"] = ph
        if sess.get("poll_seconds"):                     # server interval wins over the POLL_SECONDS fallback
            self.poll = float(sess["poll_seconds"])
        eid = sess.get("event_id")
        if ph == "OPEN" and eid:
            if eid in self.s["accepted"] or eid in self.s["failed"]:
                pass
            elif not (sess.get("as_of") and sess.get("next_session") and sess.get("session_id")):
                self.emit("ERROR", "OPEN_SESSION_INCOMPLETE", {"keys": sorted(k for k, v in sess.items() if v)}, eid)
            elif eid in self.s.get("pending", {}):          # crash between persist and receipt: identical retry
                self._submit(sess, self.s["pending"][eid], time.time())
            else:
                self._guarded_event(sess)
        elif ph == "FINISHED":
            st2, b, _ = self.client.bars(self.bars_limit)
            if st2 == 200 and isinstance(b, dict) and b.get("bars"):
                clean, _ = data.validate_bars(b["bars"], as_of=b.get("as_of"))
                self.hist = pd.concat([self.hist, clean]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
                self._mature()
                self.s["settled"] = sess["session_id"]
                self.poll = max(self.poll, 15)             # nothing left to predict; slow, evidence-only polling
        self.flush_evidence()
        self.save()
        return ph

    def _guarded_event(self, sess):
        """Any unexpected failure inside the pipeline still ends in a justified abstention, never a silent miss."""
        try:
            self.process_event(sess)
        except Exception as e:
            eid = sess["event_id"]
            try:
                self.emit("ERROR", "EVENT_EXCEPTION", {"error": repr(e)[:300]}, eid)
                if eid not in self.s["accepted"] and eid not in self.s.get("pending", {}) and eid not in self.s["failed"]:
                    reason = "INSUFFICIENT_DATA" if self.cur_sha else "INVALID_DATA"
                    self._abstain(sess, reason, self.cur_sha, time.time())
            except Exception:
                pass

    def run_forever(self, stop=None):
        while not (stop and stop.is_set()):
            try:
                self.step()
            except Exception as e:
                self.emit("ERROR", "LOOP_EXCEPTION", {"error": repr(e)[:300]})
            if stop is not None and self.sleep is time.sleep:
                stop.wait(self.poll)                 # returns at once when a reconnect replaces this loop
            else:
                self.sleep(self.poll)

    def connect_replay(self, client, session_id=""):
        """Point a running agent at an instructor server (used by POST /connect). Never records the token."""
        with self.lock:                              # waits for any step in flight, so a step never mixes two servers
            self.client, self.mode = client, "replay"
            if session_id:
                self.session_id = session_id
            self.s.pop("poll_err", None)
            self.s.pop("settled", None)              # a new server/session starts unsettled
            self.s["state"] = "CONNECTING"
            self.save()
            u = getattr(getattr(client, "c", None), "base_url", None)
            host = f"{u.host}:{u.port}" if u is not None and u.port else (u.host if u is not None else "mock")
            jl(self.ev / "connections.jsonl", {"timestamp_utc": now(), "host": host, "session_id": session_id or None})

    def status(self):
        s = self.s
        return {"roll_no": self.roll, "last_event_id": s["last_event_id"], "state": s["state"], "last_action": s["last_action"],
                "model_version": (s["model"] or {}).get("version"), "drift_detected": s["drift_detected"],
                "last_receipt_id": s["last_receipt_id"]}
