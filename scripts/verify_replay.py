"""Scenario runner for the live replay rig (compose.test.yaml). Writes evidence/verification/replay_report.json.
Run: python scripts/verify_replay.py"""
import json, subprocess, time, urllib.request, pathlib, sys

APP, MOCK, PROM, AM = "http://localhost:8000", "http://localhost:9000", "http://localhost:9090", "http://localhost:9093"
R = []


def get(url, post=False):
    req = urllib.request.Request(url, method="POST" if post else "GET")
    return json.loads(urllib.request.urlopen(req, timeout=10).read() or b"null")


def metrics():
    out = {}
    for l in urllib.request.urlopen(APP + "/metrics").read().decode().splitlines():
        if l.startswith("nvda_") and not l.startswith("#") and "_created" not in l and "_bucket" not in l:
            k, v = l.rsplit(" ", 1)
            out[k] = float(v)
    return out


def wait(cond, t=40):
    end = time.time() + t
    while time.time() < end:
        try:
            r = cond()
            if r:
                return r
        except Exception:
            pass
        time.sleep(1)
    return None


def stats():
    return get(MOCK + "/admin/stats")


def alerts():
    return {a["labels"]["alertname"]: a["state"] for a in get(PROM + "/api/v1/alerts")["data"]["alerts"]}


def slack_total():
    t = urllib.request.urlopen(AM + "/metrics").read().decode()
    ok = [float(l.split()[-1]) for l in t.splitlines() if l.startswith('alertmanager_notifications_total{integration="slack"')]
    bad = sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith('alertmanager_notifications_failed_total{integration="slack"'))
    return ok[0] if ok else 0, bad


def check(name, ok, detail=""):
    R.append({"scenario": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name, "|", detail, flush=True)


def nxt(n=1):
    for _ in range(n):
        want = stats()["predictions"] + 1
        get(MOCK + "/admin/next", post=True)
        wait(lambda: stats()["predictions"] >= want, 30)


s0 = stats()
check("S0 listener auto-started, first event accepted", s0["predictions"] >= 1, f"predictions={s0['predictions']} evidence={s0['evidence']}")

# S1 clean events
nxt(3)
s = stats()
check("S1 clean events: one accepted prediction per event", s["predictions"] == 4 and s["pred_posts"] == 4, f"predictions={s['predictions']} posts={s['pred_posts']}")
time.sleep(6)
check("S1b repeated polls are not new decisions", stats()["pred_posts"] == 4, f"posts={stats()['pred_posts']}")

# S2 malformed latest bar -> abstain + data-quality alert -> Slack
slack0 = slack_total()
get(MOCK + "/admin/corrupt", post=True)          # corrupts the next released event
nxt(1)
st = stats()
check("S2 malformed latest bar abstains INVALID_DATA", ["ABSTAINED", "INVALID_DATA"] in st["statuses"], f"statuses={st['statuses']}")
m = metrics()
check("S2b validation failure + ABSTAINED counters", m.get("nvda_data_validation_failures_total", 0) >= 1 and m.get('nvda_predictions_total{status="ABSTAINED"}', 0) >= 1, str({k: v for k, v in m.items() if "validation" in k or "ABSTAINED" in k}))
a = wait(lambda: alerts().get("DataQualityFailure") in ("pending", "firing") and alerts(), 60)
check("S2c DataQualityFailure alert raised in Prometheus", a, str(a))

# S3 transient 503 on predictions: same payload retried, accepted
sub0 = metrics().get("nvda_submission_failures_total", 0)
get(MOCK + "/admin/fail?predictions=2", post=True)
nxt(1)
st = stats()
check("S3 503x2 then accepted (retry, one accepted record)", st["pred_posts"] >= st["predictions"] + 2 and metrics()["nvda_submission_failures_total"] >= sub0 + 2,
      f"posts={st['pred_posts']} predictions={st['predictions']} failures={metrics()['nvda_submission_failures_total']}")

# S4 restart persistence
before = (stats()["predictions"], stats()["pred_posts"], get(APP + "/agent/status")["model_version"])
subprocess.run(["docker", "compose", "-f", "compose.yaml", "-f", "compose.test.yaml", "restart", "app"], check=True, capture_output=True)
wait(lambda: get(APP + "/ready")["ready"], 90)
time.sleep(8)
after = (stats()["predictions"], stats()["pred_posts"], get(APP + "/agent/status")["model_version"])
check("S4 restart: no new decision/POST, same model, listener resumed", before == after, f"before={before} after={after}")
nxt(1)
check("S4b listener continues after restart", stats()["predictions"] == before[0] + 1, f"predictions={stats()['predictions']}")

# S5 evidence outage must not delay predictions
e0 = stats()["evid_posts"]
get(MOCK + "/admin/fail?evidence=40", post=True)
t0 = time.time()
nxt(2)
check("S5 evidence outage: predictions still accepted on time", stats()["predictions"] == before[0] + 3 and time.time() - t0 < 40, f"took={time.time() - t0:.1f}s")
get(MOCK + "/admin/fail?evidence=0", post=True)
backlog0 = stats()["evidence"]
ok = wait(lambda: stats()["evidence"] > backlog0 + 5, 60)
check("S5b evidence backlog drains after outage", ok, f"evidence {backlog0}->{stats()['evidence']}")

# S6 drift -> retrain -> promote/reject -> alert
get(MOCK + "/admin/shock?mult=30&back=35", post=True)
nxt(1)
acts = wait(lambda: {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"} <= set(stats()["evidence_actions"]) and stats()["evidence_actions"], 60)
check("S6 drift detected -> retrain requested -> trained -> gated", acts, str(stats()["evidence_actions"]))
wait(lambda: metrics()['nvda_model_retrains_total{outcome="promoted"}'] + metrics()['nvda_model_retrains_total{outcome="rejected"}'] >= 1, 40)
m = metrics()
check("S6b promoted-or-rejected recorded + drift gauge", m.get("nvda_drift_detected") == 1 and (m['nvda_model_retrains_total{outcome="promoted"}'] + m['nvda_model_retrains_total{outcome="rejected"}']) >= 1,
      str({k: v for k, v in m.items() if "retrains" in k or "drift" in k}))
a = wait(lambda: alerts().get("DriftDetected") in ("pending", "firing") and alerts(), 60)
check("S6c DriftDetected alert raised", a, str(a))
nxt(1)
check("S6d predictions continue during/after retrain", stats()["predictions"] >= before[0] + 5, f"predictions={stats()['predictions']}")

# Slack delivery
ok = wait(lambda: slack_total()[0] > slack0[0], 90)
check("S7 Alertmanager delivered to Slack (notification counter up, no failures)", ok and slack_total()[1] == slack0[1], f"slack before={slack0} after={slack_total()}")

# S8 finish
get(MOCK + "/admin/finish", post=True)
wait(lambda: get(APP + "/agent/status")["state"] == "FINISHED", 30)
check("S8 FINISHED state, no further predictions", get(APP + "/agent/status")["state"] == "FINISHED", str(get(APP + "/agent/status")))

p = pathlib.Path("evidence/verification"); p.mkdir(parents=True, exist_ok=True)
(p / "replay_report.json").write_text(json.dumps({"results": R, "final_mock_stats": stats(), "final_metrics": metrics()}, indent=1))
print(f"\n{sum(r['pass'] for r in R)}/{len(R)} passed")
sys.exit(0 if all(r["pass"] for r in R) else 1)
