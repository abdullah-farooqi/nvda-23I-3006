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

## Test / train
`make test` (pytest in the container) and `make train` (train + gate on `DATASET_PATH`). Locally: `PYTHONPATH=src pytest tests`.
`PYTHONPATH=src python scripts/mlflow_runs.py` regenerates the MLflow lineage (v1 -> v2 snapshot) in `evidence/`.

## Layout
`src/nvda/` data, features, model, drift, agent, client, api, metrics - `tests/` - `monitoring/` - `evidence/` (manifest, MLflow db, models, traces) - `data/nvda.csv.dvc` (tags `data-v1`, `data-v2`).

## Agent states
`STARTING, WAITING, OPEN, CLOSED, FINISHED, POLL_ERROR`; last_action is one of FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR.

## Limitations
Research simulation, not investment advice. The probability edge over a base-rate baseline is small. Drift thresholds were calibrated on 5 years of one stock. Tested against a mock of the market contract only until the instructor replay.
