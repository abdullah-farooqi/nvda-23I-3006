"""The page with a box where the instructor pastes a server URL (GET /, POST /connect, GET /ui/state)."""
import json, logging, re, threading, time
import pytest
from fastapi.testclient import TestClient
from conftest import synth

TOKEN = "SECRET-TOKEN-abc123xyz"


class Dead:
    """A server that never answers (wrong IP)."""
    def session(self): return None, {"error": "ConnectError"}, {}
    bars = post_prediction = post_event = lambda self, *a, **k: (None, {"error": "ConnectError"}, {})


def wait(f, t=40):
    end = time.time() + t
    while time.time() < end:
        v = f()
        if v:
            return v
        time.sleep(0.05)
    return False


@pytest.fixture
def app(tmp_path, monkeypatch):
    from mock_market import Mock
    full = synth(900)
    full.iloc[:700].to_csv(tmp_path / "d.csv", index=False)
    mock = Mock(full, 700)
    for k, v in dict(ROLL_NO="23I-3006", DATA_MODE="offline", DATASET_PATH=str(tmp_path / "d.csv"), EVIDENCE_PATH=str(tmp_path / "ev"),
                     MLFLOW_TRACKING_URI=f"sqlite:///{tmp_path}/m.db", POLL_SECONDS="0.05", MARKET_API_TOKEN=TOKEN, SESSION_ID="s1",
                     UI_CONNECT="1").items():
        monkeypatch.setenv(k, v)
    from nvda import api
    calls = []
    monkeypatch.setattr(api, "make_client", lambda url, token: (calls.append((url, token)), mock)[1])
    with TestClient(api.app) as c:
        yield c, mock, calls, api, tmp_path / "ev"


def post(c, url, **kw):
    return c.post("/connect", json={"market_api_url": url, **kw})


def test_page_has_an_inline_url_box_no_popup_and_no_external_resources(app):
    c, *_ = app
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert 'id="url"' in r.text and "Paste the server URL" in r.text and 'id="go"' in r.text and 'type="password"' in r.text
    assert "overlay" not in r.text and 'role="dialog"' not in r.text and "modal" not in r.text.lower()      # a box on the page, not a popup
    assert TOKEN not in r.text and not re.search(r'(src|href)="https?://', r.text) and "cdn" not in r.text.lower()


@pytest.mark.parametrize("bad", ["", "   ", "ftp://x", "http://", "http://127.0.0.1:9000", "http://169.254.169.254", "localhost:9000",
                                 "http://h:99999", "[::1]:9000", "http://0.0.0.0:80"])
def test_malformed_or_dangerous_urls_are_rejected(app, bad):
    c, mock, calls, *_ = app
    assert post(c, bad).status_code == 422 and calls == []


def test_missing_url_field_is_422(app):
    c, *_ = app
    assert c.post("/connect", json={}).status_code == 422 and c.post("/connect", content=b"x").status_code == 422


def test_no_token_anywhere_is_422(app, monkeypatch):
    c, mock, calls, *_ = app
    monkeypatch.delenv("MARKET_API_TOKEN")
    assert post(c, "203.0.113.5:9000").status_code == 422 and calls == []


def test_disabled_by_default(app, monkeypatch):
    c, mock, calls, *_ = app
    monkeypatch.delenv("UI_CONNECT")
    assert post(c, "203.0.113.5:9000").status_code == 403 and calls == []
    assert c.get("/").status_code == 200 and c.get("/ui/state").json()["connect_enabled"] is False


def test_valid_url_uses_env_token_strips_credentials_and_never_returns_a_token(app, caplog):
    c, mock, calls, api, ev = app
    caplog.set_level(logging.DEBUG)
    s0 = c.get("/ui/state").json()
    assert s0["connected"] is False and s0["connect_enabled"] is True
    r = post(c, " http://someone:pw@203.0.113.5:9000/ ")
    assert r.status_code == 200 and r.json() == {"connected": True, "mode": "replay", "market_api_url": "http://203.0.113.5:9000", "session_id": "s1"}
    assert calls == [("http://203.0.113.5:9000", TOKEN)]                    # token came from .env, credentials in the URL are gone
    wait(lambda: mock.preds)
    for body in (r.text, c.get("/ui/state").text, c.get("/agent/status").text, c.get("/").text, caplog.text,
                 (ev / "connections.jsonl").read_text(), (ev / "agent_events.jsonl").read_text(), json.dumps(mock.events, default=str)):
        assert TOKEN not in body and "pw@" not in body
    st = c.get("/ui/state").json()
    assert st["connected"] and st["market_host"] == "203.0.113.5:9000" and st["model"]["version"] == "nvda-v1"


def test_host_port_without_scheme_is_accepted(app):
    c, mock, calls, *_ = app
    assert post(c, "192.168.1.50:9000").json()["market_api_url"] == "http://192.168.1.50:9000"


def test_wrong_url_can_be_corrected_before_any_prediction_and_old_loop_stops(app, monkeypatch):
    c, mock, calls, api, ev = app
    monkeypatch.setattr(api, "make_client", lambda url, token: Dead())
    assert post(c, "203.0.113.9:9000").status_code == 200
    first = api.STATE["thread"]
    assert wait(lambda: c.get("/ui/state").json()["state"] == "POLL_ERROR")
    monkeypatch.setattr(api, "make_client", lambda url, token: mock)
    assert post(c, "203.0.113.5:9000").status_code == 200                 # not locked: nothing accepted yet
    assert wait(lambda: not first.is_alive(), 25) and wait(lambda: mock.preds)


def test_full_pipeline_after_connect_then_locked(app):
    c, mock, calls, api, ev = app
    assert post(c, "203.0.113.5:9000").status_code == 200
    assert wait(lambda: len(mock.preds) >= 1)
    for _ in range(4):                                                      # the date advances: a prediction for each new date
        n = len(mock.preds)
        mock.advance()
        assert wait(lambda: len(mock.preds) > n)
    assert all(p[1]["status"] == "ACCEPTED" and p[0]["status"] == "PREDICTED" for p in mock.preds.values())
    d = mock.full.date.iloc[690]                                            # volume x30 from before the window: restated history and drift
    mock.mutate = lambda rows: [dict(r, volume=r["volume"] * 30) if r["date"] >= d else r for r in rows]
    local = lambda: [json.loads(l) for l in open(ev / "agent_events.jsonl")]
    for _ in range(80):
        n = len(mock.preds)
        mock.advance()
        wait(lambda: len(mock.preds) > n)
        L = local()
        first = next((i for i, e in enumerate(L) if (e["action"], e["outcome"]) == ("DRIFT_CHECK", "DETECTED")), None)
        if first is not None and any(e["action"] in ("PROMOTE", "REJECT") for e in L[first:]):     # drift, then a gate decision after it
            break
    want = [("VALIDATE", "RESTATED"), ("DRIFT_CHECK", "DETECTED"), ("RETRAIN_REQUESTED", "STARTED"), ("TRAIN", None), ("QUALITY_CHECK", None)]
    # evidence is delivered at most 3 records per poll tick (by design), so wait for the central copy to catch up
    got = lambda: [(e["action"], e["outcome"]) for e in mock.events]
    assert wait(lambda: all(any(a == w[0] and (w[1] is None or o == w[1]) for a, o in got()) for w in want), 60), "missing: " + str([w for w in want if not any(a == w[0] and (w[1] is None or o == w[1]) for a, o in got())]) + " have: " + str(sorted(set(got())))
    assert any(a in ("PROMOTE", "REJECT") for a, _ in got())                 # retrain and gate decision recorded
    ids = sorted(mock.preds)
    assert ids == [f"evt-{i:04d}" for i in range(700, 700 + len(ids))]     # one accepted prediction per date, none missed
    st = c.get("/ui/state").json()
    assert st["locked"] is True and st["latest"]["status"] == "PREDICTED" and st["trace"]
    assert post(c, "203.0.113.77:9000").status_code == 409                  # no mid-session redirect to another server
    assert TOKEN not in json.dumps(mock.events, default=str) + c.get("/ui/state").text


def test_loop_stops_immediately_on_reconnect_not_after_a_full_poll_interval(tmp_path):
    from mock_market import Mock
    from nvda.agent import Agent
    full = synth(900)
    full.iloc[:700].to_csv(tmp_path / "d.csv", index=False)
    a = Agent("r", "replay", str(tmp_path / "d.csv"), tmp_path / "ev", Mock(full, 700), "s1", poll=30)     # default time.sleep
    stop = threading.Event()
    th = threading.Thread(target=a.run_forever, args=(stop,), daemon=True)
    th.start()
    time.sleep(1.5)
    t0 = time.time()
    stop.set()
    th.join(timeout=10)
    assert not th.is_alive() and time.time() - t0 < 5                         # would be about 30 s with a plain sleep
