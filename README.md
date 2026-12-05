# NVDA Market Intelligence (MLOps)

A self-operating service that estimates the probability that NVDA closes higher on the next trading session, submits that estimate to the instructor's server by itself, watches its own data and accuracy for drift, retrains when needed behind a quality gate, and keeps evidence of everything it does.

Student: 23I-3006. Repository: https://github.com/abdullah-farooqi/nvda-23I-3006

This is a research simulation, not investment advice.

Companion documents: `docs/ASSIGNMENT.md` (the specification), `PLAN.md` (the plan written before any code), `DECISIONS.md` (every design decision with its reason and numbers), `challenge.md` (the diagnosis log: 20 defects found and fixed, with proof), `prompts.jsonl` (the AI-assistance log), `evidence/verification/` (screenshots and reports).

## Contents
1. [Start here](#1-start-here)
2. [What the system does, in one pass](#2-what-the-system-does-in-one-pass)
3. [Planning](#3-planning)
4. [Assumptions](#4-assumptions)
5. [Architecture](#5-architecture)
6. [Data: validation and features](#6-data-validation-and-features)
7. [Model, training, quality gate, rollback](#7-model-training-quality-gate-rollback)
8. [Drift detection](#8-drift-detection)
9. [The agent: one event from start to finish](#9-the-agent-one-event-from-start-to-finish)
10. [Service API and metrics](#10-service-api-and-metrics)
11. [Monitoring and alerts](#11-monitoring-and-alerts)
12. [Deployment](#12-deployment)
13. [Testing and verification](#13-testing-and-verification)
14. [Results, honestly](#14-results-honestly)
15. [Limitations and what I would do next](#15-limitations-and-what-i-would-do-next)
16. [Repository layout and command cheat sheet](#16-repository-layout-and-command-cheat-sheet)
17. [Use of AI](#17-use-of-ai)

---

## 1. Start here

```
cp .env.example .env          # set ROLL_NO and SLACK_WEBHOOK_URL (MARKET_API_* only for replay)
docker compose up --build -d
curl localhost:8000/ready
```

There is no manual dataset step. The dataset is tracked by DVC, so a fresh clone has no `data/nvda.csv`. At start the service restores it from the committed DVC store (`./dvcstore`), checks its hash, and refuses to run on a corrupted copy.

Offline versus replay is only the `DATA_MODE` value in `.env`. Replay needs `MARKET_API_URL`, `MARKET_API_TOKEN` and `SESSION_ID`, and the service refuses to start without them. In replay mode the polling loop starts by itself with the service. Nothing needs to be triggered.

| Address | What |
|---|---|
| `:8000` `/health` `/ready` `/prediction/latest` `/metrics` `/agent/status` | the service API |
| `:9090` | Prometheus (localhost only) |
| `:9093` | Alertmanager, sends to Slack (localhost only) |
| `:3001` | Grafana, dashboard "NVDA Market Intelligence" (localhost only) |

Never run `docker compose down -v`. The named volume `evidence` holds receipts, raw snapshots, model files and traces.

### For the evaluator
The service never needs inbound access. In replay it only makes outbound, authenticated calls to `MARKET_API_URL`.
1. Clone the repository and copy your `.env` into the root (`ROLL_NO`, `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, optional `SLACK_WEBHOOK_URL`). `MARKET_API_URL` may be written as `host:port` or a full URL.
2. `docker compose up --build -d`.
3. Inspect: `docker compose ps`, `docker compose logs app`, `curl localhost:8000/agent/status`, `/prediction/latest`, `/metrics`.
4. Evidence on the volume: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/` (the raw data received for each event), `models/`, `model_manifest.json`, `history.csv`, `state.json`. After the replay, `sh scripts/export_evidence.sh` copies them to `evidence/replay/`.

A prebuilt image is published to GHCR by CI on every push to `main`: `ghcr.io/abdullah-farooqi/nvda-23i-3006`.

### Public URL (Option C, opt-in)
The API can also be reached over HTTPS without opening any inbound port, using a Cloudflare Quick Tunnel (no account, no domain):
```
docker compose --profile public up -d     # the stack plus the tunnel
sh scripts/public_url.sh                  # prints the current https URL and checks /health /ready /agent/status
```
Only the app (port 8000) is exposed. The address changes whenever the tunnel container restarts. The plain `docker compose up --build -d` is unchanged, so the tunnel can never break the required command.

---

## 2. What the system does, in one pass

For every trading day the instructor releases, the agent must decide, before a deadline, "will NVDA close higher on the next session, and how sure are you". In plain steps:

1. Poll the instructor's `/v1/session` by itself. When a new event is open, fetch the market data (`/v1/bars`).
2. Check every bar. Bad bars are dropped, never repaired. If the newest bar is missing or bad, say so and abstain with a reason, rather than predict on stale data.
3. Merge the clean snapshot into local history. The snapshot is authoritative for the dates it covers.
4. Work out which earlier predictions can now be scored (the next day's close has arrived).
5. Check whether the incoming data or the model's recent accuracy has drifted. If a new alert appears, start a retrain in the background.
6. A retrained candidate replaces the serving model only if it passes a fixed quality gate. Otherwise the old model keeps serving.
7. Predict, save the exact payload to disk, submit it, retry on temporary errors with the same payload, save the receipt.
8. Send operational evidence to the instructor's evidence endpoint and keep local logs.
9. Expose health, metrics and status, and raise Slack alerts when something goes wrong.

The prediction target is `P(close[t+1] > close[t])`. A tie counts as DOWN. The direction is UP only when the probability is above 0.5.

---

## 3. Planning

### How the four hours were organised
The plan was written before code (`PLAN.md`, commit `505e5c8`) and the Git history shows how it evolved. The order was chosen so every step ended in something runnable and tested, and so the risky unknowns were met early.

| Phase | What | Why this order |
|---|---|---|
| 1 | Read the whole specification; write the plan and risk list. | The spec is long and strict. Most marks depend on contract details (idempotence, deadlines, evidence). |
| 2 | Data validation, causal features, model and gate, with tests. | Everything else depends on clean data and a model that does not cheat on its own test set. |
| 3 | DVC snapshots (v1 first 1000 rows, v2 full 1259 rows) and MLflow lineage. | Lineage must show two data versions and a gated retrain. Cheap to do early. |
| 4 | Drift detection, calibrated on real history. | Needs real data to set thresholds. Done before the agent so the agent could call it. |
| 5 | The agent, the market client, metrics, mock-API tests. | The core of the marks: automatic polling, one prediction per event, retries, evidence. |
| 6 | FastAPI service, Dockerfile, Compose, GitHub Actions CI and GHCR publish. | Deployment is required, and CI shows problems early. |
| 7 | Prometheus, Alertmanager to Slack, Grafana dashboard. | Required, and Slack is what the instructor checks. |
| 8 | Documentation set (this README, DECISIONS, submission.json, prompt log). | Required deliverables. |
| 9 | Audit rounds: probe my own work with hostile input, a live replay rig, a backtest, a fresh-clone deployment test, a remote-style run, labelled dataset versions. | Writing the code was not enough. The spec says the exercise tests diagnosis and verification against my own work. |
| 10 | Optional: Kubernetes manifests (`k8s/app.yaml`). | Bonus only, so last. Written but not run on a cluster. |

### Principles I planned around
- Smallest complete change. No framework or layer that the problem does not need. The whole service is one Python package (`src/nvda`), one app container and three monitoring containers.
- Every behaviour that the spec treats as a mark has a test that fails without it.
- Fail safe: any internal error ends in a justified abstention rather than a crash or a missing event.
- Never claim what was not run. Where something could not be tested (the real instructor API, Kubernetes, EC2), this README says so.

### Main risks I identified up front, and what I did
| Risk | Response |
|---|---|
| Looking at future data by accident (leakage). | Features use rows up to `t` only. Chronological split. Rows after `as_of` are dropped. A leak guard replaces any model trained past the event date. |
| A noisy target means a model can look better than it is. | Strong regularisation, a fixed holdout, comparison against the spec's baseline, and an honest backtest (section 14). |
| Duplicate or conflicting submissions. | Persist the payload before sending, retry the exact payload, never send a second, different record for an event. |
| Drift alarms firing all the time, or never. | Per-feature thresholds calibrated on five years of real history, then tested on 11 labelled dataset versions. |
| The instructor's server is only available at replay time. | A mock of the contract (`scripts/mock_server.py`, `tests/mock_market.py`), written from the spec, used in tests and live runs. |
| An evaluator cannot run my repo. | Fresh-clone test, CSV restore from the packaged DVC store, published image. |

---

## 4. Assumptions

I list these so a reader can judge them. Anything marked "not verified" could not be tested here.

**About the task**
1. The target is the next session's close versus today's close, taken from the server's `next_session` field, never "today plus one calendar day".
2. A tie (equal closes) is DOWN, because the spec defines UP as strictly higher.
3. The spec's own baseline is the UP fraction over up to the last 60 known labels, clipped to [0.05, 0.95]. I use exactly that rule as the reference for the gate and for performance drift.
4. Brier score is the main metric. Log-loss, accuracy and balanced accuracy are recorded too.
5. An abstention is allowed only for unsafe cases (invalid data, insufficient data, model unavailable, drift unsafe), not for ordinary uncertainty.

**About the instructor's server (not verified against the real one)**
6. It follows the contract in `docs/ASSIGNMENT.md`: bearer-token auth, `/v1/session`, `/v1/bars`, `/v1/predictions`, `/v1/agent-events`, and a final `FINISHED` phase.
7. It never calls my service. My service polls it.
8. The URL may be an IP and port, with or without `http://`. The client adds `http://` if it is missing.
9. It may release dates faster than my poll interval only at the cost of missed events, because the contract offers no way to fetch a past event. I poll at the server's `poll_seconds`.
10. A snapshot may contain a repaired earlier bar and may revise earlier values. The snapshot is authoritative for its covered dates.
11. Malformed data (null close, duplicate date, negative volume, inconsistent OHLC) is a data-quality problem and must not be counted as statistical drift.

**About data**
12. The development CSV (1,259 rows, 2013-02-08 to 2018-02-07) is the only training data. In that file 54.1% of days are up-days.
13. Prices in the replay are on the same scale as the development CSV. If the server restates old values, the app reports it and retrains.
14. Five years of one stock is a small sample, so drift thresholds are conservative (they favour few false alarms over fast detection).

**About operation**
15. The machine running the stack stays on, online, and awake for the replay, and runs the replay in only one place (two copies using the same roll number would conflict).
16. The Slack webhook is supplied by the user through `.env` and is never committed.
17. Docker, Docker Compose and Git are available. Docker Hub can be slow, so images are cached and the first build can take a long time.

---

## 5. Architecture

```
                       outbound only (no inbound access needed)
   +---------------------------------------------------------------+
   |                  Instructor server (URL/IP)                   |
   |  GET /v1/session   GET /v1/bars   POST /v1/predictions        |
   |                                   POST /v1/agent-events       |
   +------------------------------^--------------------------------+
                                  | httpx client (retries, timeouts)
   +------------------------------+--------------------------------+
   | app container (FastAPI + replay listener thread)              |
   |                                                               |
   |  client.py -> agent.py ------------------------------------+  |
   |                 | data.py     validate, warnings, hashes   |  |
   |                 | features.py causal features and label    |  |
   |                 | model.py    train, gate, predict         |  |
   |                 | drift.py    data drift, performance drift|  |
   |                 | dataset.py  restore CSV from DVC store   |  |
   |                 +-> metrics.py (Prometheus counters/gauges)|  |
   |  api.py: /health /ready /prediction/latest /metrics        |  |
   |          /agent/status                                     |  |
   |                                                            |  |
   |  volume `evidence`: state.json, history.csv, snapshots/,   |  |
   |    models/, predictions.jsonl, agent_events.jsonl,         |  |
   |    agent_receipts.jsonl, mlflow.db, mlartifacts/,          |  |
   |    model_manifest.json                                     |  |
   +------------------------+-----------------------------------+
                            | scrape /metrics every 10s
              +-------------v-----------+     +-----------------+
              | Prometheus (rules)      | --> | Alertmanager    | --> Slack
              +-------------+-----------+     +-----------------+
                            |
                      +-----v-----+
                      |  Grafana  |
                      +-----------+
```

| Piece | File | Job |
|---|---|---|
| Strict validator | `src/nvda/data.py` | Drops invalid bars (never repairs), reports suspicious ones, computes the canonical data hash. |
| Features | `src/nvda/features.py` | 12 causal features and the next-day label. |
| Model | `src/nvda/model.py` | Train, evaluate, quality gate, save and load with a hash, predict. |
| Drift | `src/nvda/drift.py` | Data drift (KS test) and performance drift (rolling Brier against a causal baseline). |
| Agent | `src/nvda/agent.py` | The whole event policy, persistence, retries, evidence, retraining. |
| Client | `src/nvda/client.py` | HTTP calls to the instructor. Returns status, body and headers, never raises. |
| API | `src/nvda/api.py` | FastAPI app and lifespan. Starts the listener in replay mode. |
| Metrics | `src/nvda/metrics.py` | Prometheus metrics. |
| Dataset restore | `src/nvda/dataset.py` | Restores `nvda.csv` from the DVC store, verified by hash. |
| Training entry | `src/nvda/train.py` | `make train`. |

Design choices behind this shape:
- One process, one package. The listener is a thread inside the API process, so there is one place that writes state, guarded by one lock.
- State is a JSON file on a named volume, written atomically, so a restart resumes exactly where it stopped (no duplicate decision, same model hash).
- Retraining runs in a background thread so polling and predicting are never delayed. Only one retrain runs at a time.

---

## 6. Data: validation and features

### Dataset and versions
`data/nvda.csv` has 1,259 daily bars (date, open, high, low, close, volume), tracked by DVC (`data/nvda.csv.dvc`). Two Git tags mark two snapshots: `data-v1` (first 1,000 rows) and `data-v2` (all 1,259 rows). Both are stored in the committed `dvcstore/`, so they can be retrieved without any remote. MLflow runs record the DVC revision and the file hash.

### Validation rules (strict filtering, `data.py`)
A bar is kept only if all of these hold. A bar that fails any rule is dropped and the reason is recorded. Nothing is repaired or guessed.

| Reason | Rule |
|---|---|
| `malformed` | the row is a dict |
| `bad_date` | the date matches `YYYY-MM-DD` exactly and is a real date |
| `future_date` | the date is not after the event's `as_of` |
| `non_numeric` | open, high, low, close, volume are finite numbers (not bool, NaN, inf) |
| `price_out_of_range` | prices are positive and at most 1,000,000 |
| `ohlc_inconsistent` | low is at most open and close, high is at least open and close |
| `bad_volume` | volume is a whole number, not negative, at most 1e12 |
| duplicates | every copy of a duplicated date is dropped, because I cannot know which is right |

If the whole body is not a list, the snapshot is rejected as `bars_not_a_list`. The validator never raises, including on 400 random hostile inputs in the tests.

Valid but suspicious patterns are kept and reported as warnings: a one-day move over 42% (possible unadjusted split) and a calendar gap over 10 days (possible missing sessions). A warning is counted once, when the new bar arrives, not on every later event.

### Snapshot handling at each event
- The newest clean bar must equal `as_of`. If not, the event is abstained as `INVALID_DATA`, and the validation-failure counter increases. The service never predicts on stale history.
- The clean snapshot is merged into history with the snapshot winning for the dates it covers. A date the snapshot now reports as malformed keeps my earlier valid copy rather than leaving a hole.
- Bars dated after `as_of` can never enter history or training.
- If the snapshot gives different values for a date I already held, that is reported as `RESTATED` (with the dates), counted, alerted on, and triggers a retrain on the corrected history.
- The raw snapshot is saved to `snapshots/<event_id>.json` before any cleaning, and its canonical SHA-256 (the spec's serialisation) is sent with the prediction.

### Features (`features.py`)
Twelve features, each computed from rows up to day `t` only: log returns over 1, 2, 3, 5, 10 and 20 days, 10-day and 20-day return volatility, the high-low range over close, the overnight gap (open versus the previous close), the change in log volume, and log volume relative to its 20-day mean. The label at `t` is whether the next close is higher; the last row has no label.

---

## 7. Model, training, quality gate, rollback

**Model.** Logistic regression with a very strong penalty (`C = 0.001`), behind a winsorising step (clip each feature to the 1st to 99th percentile fitted on the training rows) and a standard scaler. Rows are weighted by recency (half-life 250 rows) so a recent regime change is visible to a retrain.

Why so simple and so heavily regularised: next-day direction of one stock is close to noise. On the walk-forward backtest, a weaker penalty (`C = 1`) scores a worse Brier (0.2562) than the base rate. The strong penalty keeps probabilities close to the base rate and minimises the scored Brier. CPU-only, trains in about a second.

**Split.** Chronological. The last 20% of labelled rows is the holdout. The candidate that gets evaluated is a model that never saw the holdout. The serving model is then refit on all rows. (An earlier version scored the refit model on its own training rows, so the gate could never reject. That was defect 2 in `challenge.md`.)

**Metrics recorded** for every run: Brier, log-loss, accuracy, balanced accuracy, the baseline Brier on the same holdout, the data hash, the DVC revision, and the training cutoff date.

**Quality gate (frozen in code, not configurable).** A candidate is promoted only if its Brier on the holdout is lower than the baseline's, and lower than the serving model's by at least 0.0005 on the same holdout. The very first model may be at most 0.002 worse than the baseline, because something must serve. A candidate that fails does not replace the serving model.

**Retraining triggers.**
- A new drift alert (data or performance) starts a retrain.
- A restated history starts a retrain on the corrected data.
- If a retrain is blocked (fewer than 200 labelled rows), the attempt is recorded and resumes automatically when enough data arrives.
- While a drift alert stays active, a retrain is retried every 20 events, so a rejection is not final if the data keeps moving.
- A leak guard retrains if the serving model's training cutoff is later than the event date.

**Rollback and provenance.** Every model is saved with a SHA-256 under `models/`. Promotion switches the serving model and updates `model_manifest.json` (path, version, hash, training cutoff, dataset hash and DVC revision, MLflow run ID, validation metrics). A rejected candidate leaves the old model serving. On restart the serving model is reloaded from its file (its hash is recorded in the manifest and sent with every prediction). If the model file is missing, the agent retrains at boot; if that is impossible it abstains with `MODEL_UNAVAILABLE`. Note: the hash is not re-verified when the file is loaded, which is a gap I would close next.

**Tracking.** MLflow (SQLite store, artifacts on the evidence volume) records each run with parameters, metrics and tags. `scripts/mlflow_runs.py` regenerates the lineage: an initial run on `data-v1` and a gated retrain on `data-v2`.

---

## 8. Drift detection

The spec asks for detection of changes in data and in prediction performance, with a justified method and thresholds. Thresholds are frozen in `src/nvda/drift.py`.

**Data drift.** A two-sample Kolmogorov-Smirnov test compares the last 30 bars with the up to 250 bars before them, separately for three series: daily return, 5-day volatility and log volume. Each has its own threshold on the KS statistic: return 0.40, volatility 0.65, log volume 0.75. A series is flagged when its statistic exceeds its threshold. At least 100 reference bars are required, otherwise the check is skipped and says why.

Why per-feature thresholds: a single global threshold alarmed on about half of normal history, because volume and volatility are far noisier than returns. The thresholds were set by walking the real five-year history so that normal data gives no alarms (0 alarms in 1,109 checks).

**Performance drift.** Once at least 40 predictions have matured, the model's Brier over the last 40 is compared with a causal baseline: the UP fraction of the up to 60 labels known before the window, clipped like the spec baseline. Drift is flagged if the model is worse than that baseline by more than 0.03. The baseline is built only from labels known before the window; an earlier version used the window's own labels (hindsight), which falsely alarmed on 8.3% of normal windows and now alarms on 0%.

**Malformed data is not drift.** Bad rows are removed before the drift check, and they are counted as data-quality failures, never as statistical drift.

**Tested on 11 labelled dataset versions** (`scripts/drift_versions.py`, files in `data/drift/`, result in `evidence/verification/drift_versions.json`). Each version applies one known change to the last 120 bars:

| Version | Change | Detected | Bars after the change |
|---|---|---|---|
| v00 control | none | no | |
| v01 / v03 | volume x30 / volume x0.05 | yes | 23 |
| v02 | volume ramp 1x to 10x | yes | 33 |
| v04 | volatility x3 | yes | 57 |
| v05 | volatility x0.3 | yes | 24 |
| v06 / v07 | extra +3% / +1% a day | yes | 13 / 24 |
| v07b | extra +0.3% a day | no, by design | |
| v08 | one-day 2x price jump | no, a warning | |
| v09 | 12 malformed rows | no, validation failures and justified abstentions | |

Replayed end to end through the whole agent, every version got an accepted prediction for all 119 events; drifting versions requested 2 to 4 retrains with gate decisions recorded; the control and v07b needed none.

Known limits: detection needs the 30-bar window to fill, so delay is 13 to 57 bars; a small slow shift is deliberately ignored; thresholds come from one stock over five years.

---

## 9. The agent: one event from start to finish

The listener polls `/v1/session` every `poll_seconds` (the server's value, falling back to `POLL_SECONDS`). Phases handled: `WAITING`, `OPEN`, `CLOSED`, `FINISHED`. A failed poll sets the state `POLL_ERROR`, records the reason once per change (unreachable, `HTTP_401`, and so on), and the loop keeps going and recovers by itself.

For a new `OPEN` event:

1. **Fetch.** `GET /v1/bars?limit=BARS_LIMIT`. The response's `(session_id, event_id, as_of)` must match the session response; if the event changed in between, discard and poll again. Save the raw snapshot.
2. **Validate** (section 6). Emit a `VALIDATE` evidence record with issues, warnings and restated rows.
3. **Abstain** with `INVALID_DATA` if the hash cannot be computed, or the newest clean bar is not `as_of`.
4. **Merge** into history and save `history.csv`.
5. **Mature labels.** Any earlier prediction whose target date is now visible is scored. Brier gauges update.
6. **Drift check** (data and performance), in a try block so a monitoring bug cannot cost a prediction. Emit `DRIFT_CHECK` for every event.
7. **Retrain** if triggered (section 7), in the background.
8. **Predict** with a model and its metadata read together under the lock, so a promotion mid-event cannot mix them. A non-finite probability becomes `INSUFFICIENT_DATA`.
9. **Submit.** Build the envelope (schema version, roll number, session, event, symbol, `as_of`, `target_date` from the server's `next_session`, status, direction, probability, model version and hash, `trained_through`, data hash, `drift_detected`, reason code). Save it to `state.json` as pending before sending. `POST /v1/predictions`.
10. **Retry policy.** Retry the exact same payload on 429, 503, other server errors and transport errors, honouring `Retry-After` (seconds or an HTTP date, capped at 30 seconds), and never past `deadline_utc`. Stop at once on 401, 403, 409 or 422, which retrying cannot fix, and record why. A 200 or 201 without a `receipt_id` is not counted as accepted. At most 60 attempts.
11. **Record.** On acceptance, store the receipt in `predictions.jsonl`, `agent_receipts.jsonl` and `state.json`. Pending is cleared.

**Idempotence.** One final record per (session, roll number, event). A repeat poll of the same event does nothing. After a restart, a pending payload is re-sent unchanged; an accepted event is never re-decided. A terminal failure is remembered in a `failed` map so it is not retried on every poll.

**Exception safety net.** Any unexpected error inside event processing is caught and turned into a justified abstention for that event, so one bug cannot silence the service or lose an event.

**Evidence.** Every action is written locally to `agent_events.jsonl` and queued for `POST /v1/agent-events`. Actions used: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR. Delivery is asynchronous, at most three records per poll tick, retried after failures, with unique evidence IDs and each body well under 64 KiB. Details are made JSON-safe (NaN and infinity become null). An evidence outage does not delay predictions.

**FINISHED.** The final response (null event, no next session) is handled once; the agent then only flushes remaining evidence and stops fetching bars.

---

## 10. Service API and metrics

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status":"ok","roll_no":...}` as soon as the process is up |
| `GET /ready` | `{"ready":true,"model_version":...}` (HTTP 200) once a model is loaded, otherwise `{"ready":false,...}` with HTTP 503 |
| `GET /prediction/latest` | the latest submitted prediction envelope, or `{"error":"no prediction yet"}` |
| `GET /metrics` | Prometheus text format |
| `GET /agent/status` | roll number, last event id, state, last action, model version, drift flag, last receipt id |
| `GET /` | the status page with a box where the instructor pastes the server URL (section 10a) |
| `GET /ui/state` | read-only JSON for that page (no secrets) |
| `POST /connect` | `{"market_api_url": ..., "market_api_token"?: ..., "session_id"?: ...}`; off unless `UI_CONNECT=1` |

### 10a. The connect page
Open the service address in a browser (`http://<host>:8000/`, or the tunnel URL). The page has a box labelled "Paste the server URL here". The instructor pastes the URL (for example `http://203.0.113.5:9000` or just `203.0.113.5:9000`) and presses Connect. From then on everything is automatic: the service polls that server, fetches and validates the data, checks drift, retrains behind the quality gate, and submits a prediction for every new date. The access token and session id come from `.env` (`MARKET_API_TOKEN`, `SESSION_ID`) unless filled in under "Advanced". The page also shows the connection state, serving model, drift flag, the latest prediction and the latest pipeline events, refreshed every 2.5 seconds. It uses no external scripts or fonts.
Because the service may be reachable from the internet, `POST /connect` is guarded:
- It works only when `UI_CONNECT=1` is set in `.env` (default `0`). Otherwise it returns 403 and the page says so.
- Once a prediction has been accepted in this run it returns 409, so nobody can redirect a live session to another server. A wrong URL can still be corrected before the first prediction. Restarting the service clears the lock.
- It accepts only `http://` or `https://` URLs with a host; loopback, link-local (including the cloud metadata address) and unspecified addresses, `localhost` and bad ports are rejected with 422. Credentials inside the URL are stripped.
- The token is never returned, logged or written to the evidence files; `/ui/state` and `/agent/status` contain no secrets.
Limits: a hostname that later resolves to a blocked address is not detected, and anyone who reaches the page before the instructor, with `UI_CONNECT=1`, could connect first. Leave `UI_CONNECT=0` until the replay and share the address only with the instructor.

State values: `STARTING, WAITING, OPEN, CLOSED, FINISHED, POLL_ERROR`; after a connect the state shows `CONNECTING` until the first poll answers. Last action is one of the evidence actions above.

Metrics: `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_data_quality_changes_total{kind}` (restated rows, new jumps or gaps), `nvda_drift_detected`, `nvda_drift_statistic`, `nvda_model_retrains_total{outcome}` (promoted, rejected, failed), `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`, `nvda_rolling_brier`, `nvda_model_info{version}`, `nvda_evidence_failures_total`.

---

## 11. Monitoring and alerts

Prometheus scrapes the app every 10 seconds and evaluates five rules (`monitoring/alerts.yml`). Alertmanager posts to Slack (`monitoring/alertmanager.yml`).

| Alert | Fires when | Severity |
|---|---|---|
| `DataQualityFailure` | validation failures increased in the last 10 minutes | warning |
| `DataQualityChanged` | restated history rows or new jumps/gaps in the last 10 minutes | warning |
| `DriftDetected` | `nvda_drift_detected == 1` | warning |
| `SubmissionFailures` | submission failures increased in the last 5 minutes | critical |
| `AppDown` | the app has not been scrapeable for 30 seconds | critical |

Every Slack message names the service and the roll number, shows the severity, a rounded summary and a one-line next step. The roll number is injected into the Alertmanager config when its container starts, from `ROLL_NO`. The webhook URL is written from `SLACK_WEBHOOK_URL` at container start into a file, so neither is stored in the repository. Resolved alerts are sent too.

The Grafana dashboard (provisioned from `monitoring/grafana/`, 9 panels) shows predictions by status, prediction latency, submission failures, data validation failures, drift detected, the worst drift statistic, retrains by outcome, the serving model, and the rolling Brier.

Verified live: all five alert types reached firing, Alertmanager delivered to Slack with zero failed notifications, and screenshots are in `evidence/verification/`.

---

## 12. Deployment

**Compose (the required deployment).** `docker compose up --build -d` starts: `app` (port 8000), `prometheus`, `alertmanager`, `grafana`. All four have `restart: unless-stopped`, healthchecks and bounded logs (10 MB, 3 files). Prometheus, Alertmanager and Grafana are bound to `127.0.0.1` only, because the Alertmanager interface can silence alerts. Named volumes keep the evidence, Prometheus data and Grafana data across restarts. Configuration comes from `.env` at runtime; nothing (URLs, tokens, dates) is hard-coded.

**Environment variables** (`.env.example`): `ROLL_NO`, `DATA_MODE` (`offline` or `replay`), `DATASET_PATH`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `POLL_SECONDS`, `BARS_LIMIT`, `EVIDENCE_PATH`, `UI_CONNECT`, `SLACK_WEBHOOK_URL`. Drift and gate thresholds are deliberately not configurable: the spec wants them fixed in the submitted code.

**Option A: the instructor runs the repository.** Clone, add `.env`, `docker compose up --build -d`. Tested from a real fresh clone with the CSV absent.

**Option C: public URL.** Section 1. Opt-in profile.

**Running on a cloud machine (EC2, Amazon Linux 2023).** Not required, because the service only makes outbound calls, but it gives 24/7 uptime. A 1 GB machine (`t3.micro`) cannot reliably build the image, so the setup uses the image that CI already published to GHCR (public, no login needed) through `compose.ec2.yaml`, and adds a 2 GB swap file. In the instance's browser terminal (EC2 Instance Connect, or SSH if the instance has a key pair):
```
curl -fsSL https://raw.githubusercontent.com/abdullah-farooqi/nvda-23I-3006/main/scripts/ec2_setup.sh -o ec2_setup.sh
ROLL_NO=23I-3006 SLACK_WEBHOOK_URL='<your webhook>' sh ec2_setup.sh
```
The script installs Docker and the compose plugin, clones the repository, writes `.env` (mode 600, values never printed), pulls the image, starts the stack and waits for `/ready`. For replay, edit `.env` (`DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`) and run `sudo docker compose -f compose.yaml -f compose.ec2.yaml up -d --no-build`. In the security group, allow inbound TCP 8000 (to the instructor, or anywhere), and keep 22 limited to your own address. Prometheus, Alertmanager and Grafana stay on localhost; reach them with an SSH tunnel. Give the instance an Elastic IP, otherwise its address changes whenever it is stopped. Run the replay on one machine only.
Verified: the published image, pulled without login, starts from a fresh clone with no CSV and reports ready. Not verified: the script itself on a real Amazon Linux 2023 instance, and the swap and compose-plugin steps.

**Kubernetes (optional bonus).** `k8s/app.yaml` has a deployment with probes, a service, a secret for the roll number and a horizontal autoscaler. Written, not run on a cluster. Replace `ROLL_NO: "REPLACE"` before use.

**CI/CD (`.github/workflows/ci.yml`).** On every push and pull request: install dependencies, run the test suite. The image job builds the Docker image on every push and publishes it to GHCR from `main` or a `v*` tag, using the built-in `GITHUB_TOKEN`, with tags `sha-<commit>`, `v1.N` and `latest`. The latest checked run passed both jobs.

**Making a fresh clone runnable.** `data/nvda.csv` is DVC-tracked, so it is not in Git. The compose file mounts `./dvcstore`, and `src/nvda/dataset.py` restores the CSV from it, verified against the hash in `data/nvda.csv.dvc`, before the app starts.

---

## 13. Testing and verification

I tested in layers, because each layer catches what the previous misses.

| Layer | What | Result |
|---|---|---|
| Unit, contract, fuzz and regression tests | `tests/` (`make test` runs them in the container) | 204 passing |
| Walk-forward backtest | `scripts/backtest.py` on 758 out-of-sample days | `evidence/verification/backtest.json` |
| Dataset versions | `scripts/drift_versions.py` | 11 of 11 as documented |
| Live replay rig | mock instructor in Compose, 17 scenarios (`scripts/verify_replay.py`) | 17 of 17 |
| Remote-style run | mock on the host, container reaches it by LAN IP, no triggers (`scripts/verify_remote.py`) | 13 of 13 |
| Fresh-clone deployment | clone with no CSV, then `docker compose up` | reached `/ready` |
| Monitoring | alerts, Slack, Grafana, tunnel | screenshots in `evidence/verification/` |

Test files: `test_core` (model, gate, drift basics), `test_data_filter` (validator, fuzz), `test_preprocess_model` (features, real-data checks), `test_agent`, `test_agent_edge`, `test_contract` (the instructor contract), `test_api`, `test_api_more`, `test_regressions` (one test per bug found), `test_coverage_e2e` (121 consecutive events, restated history, retry-after), `test_drift_versions`, `test_deploy` (compose and fresh-clone invariants).

What the live scenarios cover: automatic start with no action, one accepted prediction per event, repeat polls ignored, malformed bar abstained, 503 retried with the same payload and one record, restart in the middle, evidence server outage, drift then retrain then gate decision, all alerts firing, Slack delivery, `FINISHED` handled, instructor down at boot then recovering by itself, volume shift with restated history.

How I checked that tests are real: I reverted several fixes on purpose (mutation checks) and confirmed the matching test failed.

Reproduce:
```
make test                                         # tests in the container
make train                                        # train and gate on DATASET_PATH (stops the app first, restarts it)
PYTHONPATH=src pytest -q tests                    # locally
PYTHONPATH=src python scripts/backtest.py         # walk-forward backtest
PYTHONPATH=src python scripts/drift_versions.py [--e2e]
PYTHONPATH=src python scripts/mlflow_runs.py      # regenerate the MLflow lineage
```

---

## 14. Results, honestly

On 758 out-of-sample days, walk-forward (`evidence/verification/backtest.json`):

| Predictor | Brier (lower is better) |
|---|---|
| Model (as submitted) | 0.2472 |
| Spec baseline (UP fraction of the previous 60 labels) | 0.2523 |
| Always 0.5 | 0.2500 |
| Expanding long-run UP rate | 0.2476 |

Accuracy is 55.3% against a 56.1% share of up-days. The model predicts UP on 98% of days, balanced accuracy is 0.494, probabilities stay between 0.48 and 0.60, and calibration is not monotone.

What this means: the model is a base-rate predictor with a small edge over the spec baseline (about 2% better Brier). It does not predict direction. I believe this is the nature of the problem, not a bug: more flexible models were worse, and I chose to keep the strong shrinkage and say so, instead of tuning toward a flattering in-sample number. I expect only a small part of the prediction-skill marks, and the correctness, reliability and operations parts do not depend on skill.

---

## 15. Limitations and what I would do next

- **Not tested against the real instructor API.** Only against my mock written from the specification. Behaviour on the first real session may reveal differences.
- **Missed events if the server outpaces polling.** The contract gives no way to fetch a past event. Polling is at the server's interval.
- **Slow drift detection.** The 30-bar window means 13 to 57 bars to detect a change; a very small slow shift is ignored on purpose.
- **Thresholds from one stock over five years.** They favour few false alarms. With more history or stocks I would calibrate with a proper false-alarm budget.
- **The gate is conservative.** The serving model is evaluated on a holdout it may have trained on, which biases against promotion. A live promotion has not been seen in a replay run; promotion is covered by unit tests, and rejection was seen live.
- **`make train` and the running app** share the evidence volume. The Makefile stops the app first for this reason.
- **Public URL changes** on every tunnel restart. A fixed address would need an account and a domain.
- **Kubernetes and EC2** were not run.
- **Model hash on load.** The hash is recorded and submitted but not re-checked when the file is loaded.
- **MLflow artifact paths** are stored as absolute paths in the SQLite file. The model file of record is `evidence/models/` with its hash in the manifest.

Next steps if I had more time: a richer feature set and honest model comparison on more data, a window that adapts its size to volatility, a metric for event lateness against the deadline, and a staged (shadow) deployment of a candidate before promotion.

---

## 16. Repository layout and command cheat sheet

```
src/nvda/          data, features, model, drift, agent, client, api, metrics, dataset, train
tests/             unit, contract, fuzz, regression, end-to-end, drift versions, deployment
scripts/           mock_server, verify_replay, verify_remote, backtest, drift_versions,
                   mlflow_runs, fire_test_alert.sh, public_url.sh, export_evidence.sh
monitoring/        prometheus.yml, alerts.yml, alertmanager.yml, grafana/ (provisioning, dashboard)
data/              nvda.csv.dvc (tags data-v1, data-v2), drift/ (11 labelled versions)
dvcstore/          packaged DVC store (both snapshots)
evidence/          manifest, MLflow store, models, traces, verification/ (reports and screenshots)
k8s/app.yaml       optional Kubernetes manifests
compose.yaml       the stack          compose.test.yaml   replay rig with an in-Compose mock
compose.remote.yaml   remote-style run with the mock on the host
PLAN.md  DECISIONS.md  challenge.md  prompts.jsonl  submission.json  .env.example
```

| I want to | Command |
|---|---|
| start everything | `docker compose up --build -d` |
| start with the public tunnel | `docker compose --profile public up -d` then `sh scripts/public_url.sh` |
| see the service state | `curl localhost:8000/agent/status` |
| follow the logs | `docker compose logs -f app` |
| send a test alert to Slack | `sh scripts/fire_test_alert.sh` |
| export evidence after replay | `sh scripts/export_evidence.sh` |
| stop without losing evidence | `docker compose stop` |

---

## 17. Use of AI

I used an AI coding assistant (Claude Code) for planning, implementation, testing and review, as the assignment allows. Every prompt, the response summary, my decision and the verification are logged in `prompts.jsonl`. I reviewed the output, ran every claim in this document where it could be run, and recorded the defects the assistant and I found in `challenge.md`. Where something was not verified (the real instructor API, EC2, Kubernetes), this README says so.
