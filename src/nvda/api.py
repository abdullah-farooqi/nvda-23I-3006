import os, threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .client import Client
from .dataset import resolve

STATE = {"agent": None}


def build_agent():
    mode = os.getenv("DATA_MODE", "offline").lower()
    if mode not in ("offline", "replay"):
        raise SystemExit(f"DATA_MODE must be offline or replay, got {mode!r}")
    client = None
    if mode == "replay":
        miss = [k for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID", "ROLL_NO") if not os.getenv(k)]
        if miss:
            raise SystemExit(f"replay mode requires: {', '.join(miss)}")
        client = Client(os.environ["MARKET_API_URL"], os.environ["MARKET_API_TOKEN"])
    return Agent(os.getenv("ROLL_NO", ""), mode, resolve(os.getenv("DATASET_PATH", "/data/nvda.csv"), os.getenv("DVC_STORE", "/dvcstore")), os.getenv("EVIDENCE_PATH", "/evidence"), client,
                 os.getenv("SESSION_ID", ""), int(os.getenv("BARS_LIMIT", "750")), float(os.getenv("POLL_SECONDS", "5")))


@asynccontextmanager
async def lifespan(app):
    a = STATE["agent"] = build_agent()
    stop = threading.Event()
    if a.mode == "replay":                  # listener starts with the service, no manual action
        threading.Thread(target=a.run_forever, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": os.getenv("ROLL_NO", "")}


@app.get("/ready")
def ready():
    a = STATE["agent"]
    ok = bool(a and a.model is not None)
    return JSONResponse({"ready": ok, "model_version": a.s["model"]["version"] if ok else None}, status_code=200 if ok else 503)


@app.get("/prediction/latest")
def latest():
    a = STATE["agent"]
    if not a or not a.s.get("latest"):
        return JSONResponse({"error": "no prediction yet"}, status_code=404)
    return a.s["latest"]


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/agent/status")
def status():
    a = STATE["agent"]
    return a.status() if a else {"roll_no": os.getenv("ROLL_NO", ""), "last_event_id": None, "state": None, "last_action": None,
                                  "model_version": None, "drift_detected": None, "last_receipt_id": None}
