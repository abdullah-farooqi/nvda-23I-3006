# PLAN (v1, written before code)

Goal: self-operating NVDA next-day-direction service (spec: README.md). Smallest thing that scores on every rubric row.

## Architecture (one Python package `src/nvda`, one app container + monitoring containers)
- `data.py`      load CSV, validate bars (OHLC rules, dupes, nulls), canonical JSON + sha256
- `features.py`  causal features from rows <= t only; label = next close > close (ties DOWN)
- `model.py`     train (chronological split), eval (Brier/logloss/acc vs 60-label baseline), save + hash, quality gate
- `drift.py`     KS on return/volatility/log-volume windows + rolling Brier on matured labels
- `client.py`    market API client (bearer, retry, Retry-After), mock server for tests
- `agent.py`     poll loop: session -> fetch -> validate -> drift -> (retrain/gate/promote|reject) -> predict -> persist -> submit -> evidence
- `api.py`       FastAPI: /health /ready /prediction/latest /metrics /agent/status
- `evidence.py`  JSONL logs (predictions, agent_events, agent_receipts), durable pending store

## Order of work (each step ends in a passing test)
1. data + features + model + gate + tests  (leakage, validation, promotion/fallback)
2. drift + agent loop against a local mock market API (restart-safe, idempotent)
3. FastAPI + prometheus metrics, Dockerfile, compose, .env.example
4. DVC (two snapshots), MLflow (initial + retrain runs, model manifest)
5. Prometheus/Grafana/Alertmanager->Slack configs, GH Actions (test, build, push GHCR)
6. DECISIONS.md, README, submission.json, prompts.jsonl, challenge.md, (bonus) k8s

## Risks
- Real CSV not yet in repo -> synthetic fixture generator for tests; real file goes to data/nvda.csv.
- Deadline race: never block the submit path on evidence upload or training (training runs in a thread).
- Malformed latest bar -> ABSTAIN INVALID_DATA, never fabricate.
