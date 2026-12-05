import httpx


def normalize_base(url):
    """Instructors hand out "host:port"; a missing scheme would fail every poll silently."""
    u = (url or "").strip()
    return u if "://" in u else "http://" + u


class Client:
    """Thin authenticated wrapper; every method returns (http_status|None, json|None, headers)."""

    def __init__(self, base, token, timeout=10, transport=None):
        base = normalize_base(base)
        self.c = httpx.Client(base_url=base.rstrip("/"), headers={"Authorization": f"Bearer {token}"}, timeout=timeout,
                              transport=transport)

    def _do(self, method, path, **kw):
        try:
            r = self.c.request(method, path, **kw)
            try:
                body = r.json()
            except Exception:
                body = None
            return r.status_code, body, dict(r.headers)
        except httpx.HTTPError as e:
            return None, {"error": type(e).__name__}, {}

    def session(self):
        return self._do("GET", "/v1/session")

    def bars(self, limit):
        return self._do("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload):
        return self._do("POST", "/v1/predictions", json=payload)

    def post_event(self, payload):
        return self._do("POST", "/v1/agent-events", json=payload)
