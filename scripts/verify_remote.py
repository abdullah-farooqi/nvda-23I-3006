"""Live check against a REMOTE-style instructor: mock runs on the host, app container reaches it by LAN IP (no triggers on the app).
Setup: MOCK_HOST_IP=<lan ip> ; start mock: DATASET=data/nvda.csv START=1200 uvicorn scripts.mock_server:app --host 0.0.0.0 --port 9000
       MOCK_HOST_IP=$MOCK_HOST_IP docker compose -f compose.yaml -f compose.remote.yaml up -d app   then: python scripts/verify_remote.py"""
import json, subprocess, time, urllib.request
A, M, P = "http://localhost:8000", "http://localhost:9000", "http://localhost:9090"
def get(u, post=False):
    return json.loads(urllib.request.urlopen(urllib.request.Request(u, method="POST" if post else "GET"), timeout=10).read() or b"null")
def stats(): return get(M + "/admin/stats")
def waitfor(f, t=40):
    for _ in range(t * 2):
        try:
            v = f()
            if v: return v
        except Exception: pass
        time.sleep(.5)
    return False
def metric(name):
    out = urllib.request.urlopen(A + "/metrics").read().decode()
    return sum(float(l.split()[-1]) for l in out.splitlines() if l.startswith(name))
def evidence(): 
    cid = subprocess.run("docker compose ps -q app", shell=True, capture_output=True, text=True).stdout.strip()
    r = subprocess.run(["docker", "exec", cid, "cat", "/evidence/agent_events.jsonl"], capture_output=True, text=True).stdout
    return [json.loads(l) for l in r.splitlines() if l]
R = []
def check(name, ok, info=""):
    R.append((name, bool(ok))); print(("PASS" if ok else "FAIL"), name, info, flush=True)

check("R1 app recovers by itself when instructor appears; first event answered", waitfor(lambda: stats()["predictions"] >= 1), stats())
for k in range(5):
    n = stats()["predictions"]; get(M + "/admin/next", True); waitfor(lambda: stats()["predictions"] == n + 1)
check("R2 five date releases -> five more accepted predictions", waitfor(lambda: stats()["predictions"] >= 6), stats()["predictions"])
get(M + "/admin/corrupt", True); get(M + "/admin/next", True)
check("R3 malformed latest bar -> ABSTAINED INVALID_DATA, VALIDATE FAIL logged", waitfor(lambda: any(x["action"] == "ABSTAIN" and x["outcome"] == "INVALID_DATA" for x in evidence())) and any(x["action"] == "VALIDATE" and x["outcome"] == "FAIL" for x in evidence()))
get(M + "/admin/fail?predictions=2", True); b = stats()["predictions"]; get(M + "/admin/next", True)
check("R4 503 x2 then accepted: exactly one record for the event", waitfor(lambda: stats()["predictions"] == b + 1), (b, stats()["predictions"]))
before_rt = sum(x["action"] == "RETRAIN_REQUESTED" for x in evidence())
get(M + "/admin/shock?mult=30&back=35", True); get(M + "/admin/next", True)
check("R5 volume shift: restated history reported", waitfor(lambda: any(x["action"] == "VALIDATE" and x["outcome"] == "RESTATED" for x in evidence())))
check("R6 volume shift: drift DETECTED", waitfor(lambda: any(x["action"] == "DRIFT_CHECK" and x["outcome"] == "DETECTED" for x in evidence())))
check("R7 retrain requested, trained, gated, decision recorded", waitfor(lambda: sum(x["action"] == "RETRAIN_REQUESTED" for x in evidence()) > before_rt and any(x["action"] in ("PROMOTE", "REJECT") for x in evidence()[-40:])), sorted({x["action"] for x in evidence()}))
n = stats()["predictions"]; get(M + "/admin/next", True)
check("R8 predictions continue during/after retrain", waitfor(lambda: stats()["predictions"] == n + 1))
time.sleep(25)   # let Prometheus scrape the counters before the restart resets them (10s scrape interval)
cid = subprocess.run("docker compose ps -q app", shell=True, capture_output=True, text=True).stdout.strip()
n = stats()["predictions"]; subprocess.run(["docker", "restart", cid], capture_output=True)
get(M + "/admin/next", True)
check("R9 container restart mid-session: next event answered, no duplicate/conflict", waitfor(lambda: stats()["predictions"] == n + 1, 90) and stats()["pred_posts"] >= stats()["predictions"], stats())
check("R10 quality alerts raised in Prometheus", waitfor(lambda: {"DataQualityChanged", "DriftDetected"} <= {a["labels"]["alertname"] for a in get(P + "/api/v1/alerts")["data"]["alerts"] if a["state"] == "firing"}, 90),
      [(a["labels"]["alertname"], a["state"]) for a in get(P + "/api/v1/alerts")["data"]["alerts"]])
am = urllib.request.urlopen("http://localhost:9093/metrics").read().decode()
sent = sum(float(l.split()[-1]) for l in am.splitlines() if l.startswith('alertmanager_notifications_total{integration="slack"'))
failed = sum(float(l.split()[-1]) for l in am.splitlines() if l.startswith('alertmanager_notifications_failed_total{integration="slack"'))
check("R11 Alertmanager -> Slack delivered, 0 failed", waitfor(lambda: sum(float(l.split()[-1]) for l in urllib.request.urlopen("http://localhost:9093/metrics").read().decode().splitlines() if l.startswith('alertmanager_notifications_total{integration="slack"')) >= 1, 60) and failed == 0, (sent, failed))
get(M + "/admin/finish", True)
check("R12 FINISHED handled, listener idle", waitfor(lambda: get(A + "/agent/status")["state"] == "FINISHED", 30))
s = stats(); ev = evidence()
check("R13 every received prediction has exactly one receipt and unique evidence ids", s["predictions"] == len({e["event_id"] for e in ev if e["action"] in ("SUBMIT",) and e["outcome"] == "ACCEPTED"}) and len({e["evidence_id"] for e in ev}) == len(ev), (s["predictions"], len(ev)))
print(f"\n{sum(ok for _, ok in R)}/{len(R)} passed")
json.dump([{"scenario": n, "pass": ok} for n, ok in R], open("evidence/verification/remote_report.json", "w"), indent=1)
