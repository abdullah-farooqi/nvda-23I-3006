"""Local stand-in for the instructor API (contract v1 + agent-events). Dev/test only.
Run: DATASET=data/nvda.csv START=1200 uvicorn scripts.mock_server:app --port 9000
Advance a release: POST /admin/next   Corrupt latest bar: POST /admin/corrupt   Finish: POST /admin/finish"""
import os, time
from datetime import datetime, timedelta, timezone
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

TOKEN, SID = os.getenv("MOCK_TOKEN", "devtoken"), os.getenv("MOCK_SESSION", "dev-01")
df = pd.read_csv(os.getenv("DATASET", "data/nvda.csv"))
S = {"i": int(os.getenv("START", len(df) - 40)), "phase": "OPEN", "corrupt": False, "preds": {}, "evid": {}}
app = FastAPI()


def auth(a):
    if a != f"Bearer {TOKEN}":
        raise HTTPException(401, {"error_code": "UNAUTHORIZED", "message": "bad token"})


def eid():
    return f"evt-{S['i']:04d}"


@app.get("/v1/session")
def session(authorization: str = Header(None)):
    auth(authorization)
    d = {"session_id": SID, "symbol": "NVDA", "mode": "REPLAY", "phase": S["phase"], "as_of": df.date[S["i"]], "poll_seconds": 2,
         "event_id": None, "next_session": None, "deadline_utc": None}
    if S["phase"] == "OPEN":
        d.update(event_id=eid(), next_session=df.date[S["i"] + 1],
                 deadline_utc=(datetime.now(timezone.utc) + timedelta(seconds=90)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return d


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str = Header(None)):
    auth(authorization)
    rows = df.iloc[: S["i"] + 1].tail(limit).to_dict("records")
    if S["corrupt"] and S["phase"] == "OPEN":
        rows[-1]["close"] = None
    return {"session_id": SID, "event_id": eid() if S["phase"] == "OPEN" else None, "as_of": df.date[S["i"]], "bars": rows}


@app.post("/v1/predictions")
async def pred(r: Request, authorization: str = Header(None)):
    auth(authorization)
    p = await r.json()
    old = S["preds"].get(p.get("event_id"))
    if old is None:
        S["preds"][p["event_id"]] = (p, {"receipt_id": os.urandom(16).hex(), "accepted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "status": "ACCEPTED"})
        return JSONResponse(S["preds"][p["event_id"]][1], 201)
    return JSONResponse(old[1], 200) if old[0] == p else JSONResponse({"error_code": "CONFLICT", "message": "x"}, 409)


@app.post("/v1/agent-events")
async def evid(r: Request, authorization: str = Header(None)):
    auth(authorization)
    e = await r.json()
    old = S["evid"].get(e["evidence_id"])
    if old is None:
        S["evid"][e["evidence_id"]] = (e, {"receipt_id": os.urandom(16).hex(), "accepted_at": "now", "status": "ACCEPTED"})
        return JSONResponse(S["evid"][e["evidence_id"]][1], 201)
    return JSONResponse(old[1], 200) if old[0] == e else JSONResponse({"error_code": "CONFLICT", "message": "x"}, 409)


@app.post("/admin/next")
def nxt():
    S["i"] += 1; S["corrupt"] = False; S["phase"] = "OPEN"
    return {"event": eid()}


@app.post("/admin/corrupt")
def corrupt():
    S["corrupt"] = True
    return {"ok": True}


@app.post("/admin/finish")
def finish():
    S["phase"] = "FINISHED"
    return {"ok": True}


@app.get("/admin/stats")
def stats():
    return {"predictions": len(S["preds"]), "evidence": len(S["evid"]), "event": eid()}
