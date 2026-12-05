import ipaddress, json, os, threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from .agent import Agent
from .client import Client, normalize_base
from .dataset import resolve

STATE = {"agent": None, "stop": None, "thread": None, "host": None, "accepted_at_boot": 0}
UI_HTML = (Path(__file__).with_name("ui.html")).read_text(encoding="utf-8")


def make_client(url, token):
    return Client(url, token)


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


def _start_listener(a):
    """Stop any running poll loop, then start a fresh one (used at boot and on reconnect)."""
    if STATE["stop"]:
        STATE["stop"].set()
    old = STATE["thread"]
    if old and old.is_alive():
        old.join(timeout=20)
    stop = threading.Event()
    th = threading.Thread(target=a.run_forever, args=(stop,), daemon=True)
    th.start()
    STATE["stop"], STATE["thread"] = stop, th


def _host_of(url):
    u = urlsplit(normalize_base(url))
    return f"{u.hostname}:{u.port}" if u.port else (u.hostname or "")


@asynccontextmanager
async def lifespan(app):
    a = STATE["agent"] = build_agent()
    STATE["accepted_at_boot"] = len(a.s["accepted"])
    STATE["host"] = _host_of(os.environ["MARKET_API_URL"]) if a.mode == "replay" else None
    if a.mode == "replay":                  # listener starts with the service, no manual action
        _start_listener(a)
    yield
    if STATE["stop"]:
        STATE["stop"].set()
    STATE.update(stop=None, thread=None)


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


# ---------- connect page ----------
# POST /connect lets the instructor paste a server URL. The app is public (tunnel / cloud IP), so: it is OFF unless UI_CONNECT=1,
# it refuses once a prediction has been accepted in this run (no mid-session hijack), and it never targets loopback/link-local.
def _enabled():
    return os.getenv("UI_CONNECT", "0") == "1"


def _locked():
    a = STATE["agent"]
    return bool(a and len(a.s["accepted"]) > STATE["accepted_at_boot"])


def parse_target(url):
    """Validate an instructor URL; return scheme://host[:port][/path] with any embedded credentials removed, or raise ValueError."""
    u = urlsplit(normalize_base(url))
    if u.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://")
    host = u.hostname
    try:
        port = u.port
    except ValueError:
        raise ValueError("invalid port")
    if not host or any(c in host for c in " \t\r\n"):
        raise ValueError("URL has no host")
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError("localhost is this container, not the instructor server")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise ValueError("loopback, link-local and unspecified addresses are not allowed")
    except ValueError as e:
        if "not allowed" in str(e):
            raise
    shown = f"[{host}]" if ":" in host else host
    return f"{u.scheme}://{shown}{':' + str(port) if port else ''}{u.path.rstrip('/')}"


class ConnectIn(BaseModel):
    market_api_url: str
    market_api_token: str | None = None
    session_id: str | None = None


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(UI_HTML, headers={"Cache-Control": "no-store"})


def _trace(a, n=12):
    f = a.ev / "agent_events.jsonl"
    if not f.exists():
        return []
    with open(f, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 24576))
        lines = fh.read().splitlines()[1:] if fh.tell() > 24576 else fh.read().splitlines()
    out = []
    for raw in reversed(lines):
        try:
            e = json.loads(raw)
        except ValueError:
            continue
        out.append({k: e.get(k) for k in ("timestamp_utc", "action", "outcome", "event_id")})
        if len(out) == n:
            break
    return out


@app.get("/ui/state")
def ui_state():
    a = STATE["agent"]
    if not a:
        return {"connected": False, "connect_enabled": _enabled(), "locked": False, "trace": []}
    m = a.s["model"] or {}
    lt = a.s.get("latest") or {}
    return {"roll_no": a.roll, "connected": a.mode == "replay" and a.client is not None, "connect_enabled": _enabled(), "locked": _locked(),
            "mode": a.mode, "market_host": STATE["host"], "session_id": a.session_id or None, "state": a.s["state"],
            "last_action": a.s["last_action"], "drift_detected": a.s["drift_detected"], "last_receipt_id": a.s["last_receipt_id"],
            "model": {"version": m.get("version"), "sha256": (m.get("sha256") or "")[:16], "trained_through": m.get("trained_through")},
            "latest": {k: lt.get(k) for k in ("status", "direction", "probability_up", "as_of", "target_date")} if lt else None,
            "trace": _trace(a)}


@app.post("/connect")
def connect(body: ConnectIn):
    a = STATE["agent"]
    if not _enabled():
        raise HTTPException(403, "Connecting from the page is disabled. Set UI_CONNECT=1 in .env and restart.")
    if _locked():
        raise HTTPException(409, "A prediction was already accepted in this run; restart the service to connect to a different server.")
    try:
        base = parse_target(body.market_api_url)
    except ValueError as e:
        raise HTTPException(422, str(e))
    token = (body.market_api_token or os.getenv("MARKET_API_TOKEN", "")).strip()
    if not token:
        raise HTTPException(422, "No access token: set MARKET_API_TOKEN in .env or enter one.")
    sid = (body.session_id or os.getenv("SESSION_ID", "")).strip()
    a.connect_replay(make_client(base, token), sid)
    STATE["host"] = _host_of(base)
    _start_listener(a)
    return {"connected": True, "mode": "replay", "market_api_url": base, "session_id": sid or None}
