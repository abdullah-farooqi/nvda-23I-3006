# NVDA Market Intelligence (MLOps)
Self-operating service that estimates P(NVDA closes higher next session), submits it automatically in replay mode, watches for drift and retrains with a quality gate. Assignment text: `docs/ASSIGNMENT.md`. Rationale: `DECISIONS.md`. Plan: `PLAN.md`.

## Start
```
cp .env.example .env     # set ROLL_NO, SLACK_WEBHOOK_URL (and MARKET_API_* only for replay)
dvc pull                 # or use the committed ./dvcstore (remote "local")
docker compose up --build -d
curl localhost:8000/ready
```
Offline vs replay is only `DATA_MODE` in `.env`; replay needs `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` and refuses to start without them. Replay polling starts with the service.

| URL | What |
|---|---|
| :8000 /health /ready /prediction/latest /metrics /agent/status | service API |
| :9090 | Prometheus |
| :9093 | Alertmanager (-> Slack) |
| :3001 | Grafana (dashboard "NVDA Market Intelligence") |

## For the evaluator: how to run and inspect
The service never needs inbound access. In replay it only makes outbound, authenticated GET/POST calls to `MARKET_API_URL`.
1. Clone the repository and copy your `.env` (`ROLL_NO`, `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, optional `SLACK_WEBHOOK_URL`) into the repo root.
2. `docker compose up --build -d` starts the app, Prometheus, Alertmanager and Grafana. The listener starts by itself. Do not use `docker compose down -v`: the named volume `evidence` holds receipts and traces.
3. Inspect: `docker compose ps`, `docker compose logs app`, `curl localhost:8000/agent/status`, `/prediction/latest`, `/metrics`; Grafana on port 3001, Prometheus on 9090.
4. Evidence on the volume: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/` (raw received data), `models/` (artifacts), `model_manifest.json`. After the replay, `sh scripts/export_evidence.sh` copies them to `evidence/replay/`.
A prebuilt image is published to GHCR by the CI workflow (`.github/workflows/ci.yml`) on every push to `main`.

### Public URL (Option C)
The student API can be reached over HTTPS without opening any inbound port, using a Cloudflare Quick Tunnel (no account, no domain). It is opt-in so the plain `docker compose up --build -d` is unchanged:
```
docker compose --profile public up -d     # starts the stack plus the tunnel
sh scripts/public_url.sh                  # prints the public https URL and checks /health /ready /agent/status
```
Only the app (port 8000) is exposed; Grafana, Prometheus and Alertmanager stay private. The exposed endpoints carry no secrets. The address changes whenever the tunnel container restarts, so share the URL printed for the current run. Stop it with `docker compose --profile public stop tunnel`.

## Test / train
`make test` (pytest in the container) and `make train` (train + gate on `DATASET_PATH`). Locally: `PYTHONPATH=src pytest tests`.
`PYTHONPATH=src python scripts/mlflow_runs.py` regenerates the MLflow lineage (v1 -> v2 snapshot) in `evidence/`.

## Layout
`src/nvda/` data, features, model, drift, agent, client, api, metrics - `tests/` - `monitoring/` - `evidence/` (manifest, MLflow db, models, traces) - `data/nvda.csv.dvc` (tags `data-v1`, `data-v2`).

## Agent states
`STARTING, WAITING, OPEN, CLOSED, FINISHED, POLL_ERROR`; last_action is one of FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR.

## Limitations
Research simulation, not investment advice. The probability edge over a base-rate baseline is small. Drift thresholds were calibrated on 5 years of one stock. Tested against a mock of the market contract only until the instructor replay.
