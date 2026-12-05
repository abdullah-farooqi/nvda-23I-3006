# DECISIONS

## Problem framing
Binary classification: P(close[t+1] > close[t] | data through t). Ties = DOWN. Direction = UP iff p > 0.5.

## Model: strongly regularized logistic regression (C = 0.001)
- Alternatives considered: gradient boosting, random forest. Rejected: ~1.2k rows of near-noise daily direction; flexible models overfit and give poorly calibrated probabilities. Brier score (probability quality) is what is scored, so a model that shrinks toward the base rate is the right bias.
- C chosen from {1e-3, 1e-2, 1e-1, 1} as the value that is at/below the baseline on **both** DVC snapshots (v1 1000 rows: Brier .2460 vs .2458; v2 1259 rows: .2453 vs .2499). **Caveat:** this choice used holdout results, so the reported holdout is slightly optimistic.
- Features (all from rows <= t): log returns over 1,2,3,5,10,20 days, 10/20-day volatility, (high-low)/close, overnight gap, log-volume change and deviation from 20d mean.
- Evaluation: chronological split, last 20% of labeled rows held out; metrics Brier, log-loss, accuracy vs the spec's baseline (UP fraction over <=60 prior labels, clipped [.05,.95]). Final model is refit on all labeled rows. `trained_through` = date of the last row whose next-day close was used as a label.
- Honest result: the edge over baseline is small (Brier gain ~0.0005-0.005). Documented as a limitation.

## Data validation
Row dropped (never repaired) if: bad date, non-finite/null number, non-positive price, OHLC inconsistent, negative/fractional volume, or its date appears more than once (all copies dropped - we cannot know which is right). If the **latest** bar (as_of) is invalid -> abstain INVALID_DATA. Older invalid rows are dropped and counted in `nvda_data_validation_failures_total`.
Snapshot is authoritative for the dates it covers; earlier local history outside that range is kept. The raw snapshot is archived before any cleaning.

## Drift (frozen in `src/nvda/drift.py`)
- Data drift: two-sample KS, last 30 bars vs the 250 bars before them, on log-return, 5-day volatility, log-volume. Per-feature thresholds return .40 / volatility .65 / volume .75, set above the 99th percentile of KS on real NVDA history -> **0 alarms in 1,109 rolling checks** on real history, while a 30x volume shock is detected.
  - Rejected first attempt: one threshold (.35) vs all history fired on ~50% of history because volume trends upward and vol/volume are autocorrelated.
- Performance drift: Brier over the last 20 matured predictions exceeds the baseline Brier by > .03.
- Malformed data is a data-quality event, not drift (spec). Min 130 clean rows before any data-drift verdict.
- A **new** alert (clear -> detected) triggers retraining once; a continuing alert does not retrain again (no retrain storms).

## Retraining, quality gate, rollback (frozen in `src/nvda/model.py`)
- Retrain runs in a background thread; polling and submission are never blocked.
- Gate input is the model fitted **without** the holdout (an earlier version scored the refit model on its own training data - fixed).
- Candidate promoted iff Brier < baseline Brier AND Brier < incumbent Brier - 0.0005 on the same holdout. The first-ever model may be at most .002 worse than baseline (something must serve).
- Fail -> REJECT event, incumbent keeps serving (fallback). Insufficient labeled rows (<200) -> TRAIN BLOCKED recorded, `retrain_pending` persisted, retried automatically on later events.
- Known limit: the incumbent may have trained on part of the gate holdout, which favours it (conservative: fewer promotions).

## Agent / idempotence
Exact envelope persisted before POST; on restart a pending envelope is re-sent identically; accepted events are never re-decided. 429/503/transport errors retry within the deadline (Retry-After honoured); 401/403/409/422 are logged, not retried. Evidence goes through an outbox flushed after submission so it can never delay a prediction.

## Risks
- Real replay contract only tested against my own mock.
- Slack webhook needed for live alert proof.
- Quality gate and drift thresholds are frozen; mis-set thresholds cannot be tuned after freeze.

## Audit fixes (v2)
- Latest-bar check no longer depends on other rows being invalid: any snapshot whose newest clean bar is not `as_of` -> INVALID_DATA abstention.
- Evidence upload capped at 3 records per poll tick so a slow evidence API cannot delay the next event; failed uploads stay queued.
- After FINISHED: settle labels once, then evidence-only polling (>=15s).
- Retrain fit uses recency weights (half-life 250 rows) so a recent shift is visible to the candidate; both DVC snapshots stay at/below baseline Brier (v1 .2448 vs .2458, v2 .2452 vs .2499). Chosen after seeing holdout results (same caveat as C).
- A drift alert that stays active re-requests retraining every 20 events (covers a rejected first attempt).
- Agent step holds the state lock so the retrain thread never serialises state mid-mutation.

## Data filtration and preprocessing (v3, from deep audit)
Fuzzing the validator found real bugs: a non-dict row or list-valued date raised and would have skipped the whole event; volume 1e30, prices 1e300, date `2025-3-6` and rows dated after `as_of` were accepted. Fixed in `data.py`:
- strict ISO date regex, finite numbers only (bool/inf/NaN/huge ints rejected), price in (0, 1e6], volume integer in [0, 1e12], OHLC ordering, duplicates drop all copies, rows dated after `as_of` dropped (leak guard), non-list `bars` -> everything invalid. The validator never raises.
- Suspicious-but-valid patterns (|log return| > 0.35 in one day = possible unadjusted split; calendar gap > 10 days) are **kept and reported** as warnings in the VALIDATE evidence, not dropped: instructor-injected valid shifts must not cause abstentions.
- A snapshot that cannot be hashed (so `data_sha256` would be null) abstains INVALID_DATA, as the spec only allows null hash there. The newest clean bar must equal `as_of`, otherwise INVALID_DATA (no stale-history prediction).
- A date the snapshot now reports as malformed keeps our earlier valid copy; a valid snapshot bar overwrites ours (repairs).
- Dataset rows dropped at boot are reported (VALIDATE / DATASET_ROWS_DROPPED + metric).
- Model preprocessing: percentile (1-99) winsorizing fitted on training data only, then standardization; recency weights (half-life 250). Real NVDA CSV: 0 rejected rows, 0 warnings.
- Test suite: 131 tests incl. fuzzing, contract checks (hashes recomputed from archived artifacts), and manual mutation checks (re-introducing 6 bugs made tests fail; one gap - resend of a stored pending payload - was found and the test strengthened).

## Deep audit round (v4): workflow bugs found by probing and fixed
Each has a regression test in `tests/test_regressions.py`.
- A terminal submit error (401/403/409/422), a passed deadline or 60 failed attempts is remembered in `state.failed`; the event is never re-sent on later poll ticks or after a restart (before: re-sent every tick - blind retry).
- A 200/201 without `receipt_id` is not "accepted" (spec: never mark accepted without a receipt).
- Non-dict session/bars bodies, an OPEN session missing `as_of`/`next_session`, and unparseable deadlines no longer crash the loop; an incomplete OPEN submits nothing and logs `OPEN_SESSION_INCOMPLETE` (a null `target_date` would be a 422 anyway).
- Evidence/trace details are sanitised (NaN/inf -> null, numpy/pandas -> plain) so a NaN can never raise inside the pipeline or make the central POST body invalid JSON.
- A drift-check failure cannot cost a prediction; any other unexpected pipeline exception ends in a justified abstention (INSUFFICIENT_DATA, or INVALID_DATA if the snapshot could not be hashed) instead of a silent miss.
- Server session id is authoritative for predictions and evidence.
- If replay as_of is earlier than the dev data end, rows dated after as_of are removed from history and a model with `trained_through > as_of` is replaced (`leak_guard`) before predicting (spec: cutoff must not exceed as_of).
- Model and its metadata are read together under the lock, so a concurrent promotion cannot mix one model's probability with another model's hash.
- `/health` reads `ROLL_NO` at call time; compose healthcheck has `start_period` for the first-boot training.
- Known limit: `make train` while the app is running starts a second agent on the same evidence volume; stop the app first (`docker compose stop app`) or the running agent's in-memory state can overwrite the newly promoted model record.

## Why predictions look "wrong" (v5 backtest audit; `scripts/backtest.py`, `evidence/verification/backtest.json`)
Walk-forward on the real NVDA CSV (retrain every 20 rows from row 500, 758 out-of-sample days, past-only):
- Production model Brier .2472 vs causal 60-label baseline .2523 (skill +2.0%), always-0.5 .2500, **simple expanding UP-rate .2476**. The model adds essentially nothing over the base rate; stronger fits are worse (C=1: Brier .2562, worse than baseline). Daily NVDA direction is near-unpredictable with price/volume features, so ~55% accuracy (= the 56% up-day rate) is expected, not a bug.
- It predicts UP on 98% of days, balanced accuracy .494, probabilities .48-.60. Calibration buckets are not monotone (noise). We keep strong shrinkage deliberately: it minimises Brier, the scored metric.
- Abnormal behaviour found and fixed: performance drift compared the model with the window's own UP fraction (a hindsight baseline) and false-alarmed on 8.3% of normal windows. It now uses the causal baseline (UP fraction of up to 60 labels before the window), a 40-prediction window and margin .03 (normal-data gap: p99 +.013, max +.021) -> 0% false alarms on real history. Because the model is ~base-rate, performance drift only fires if a retrained model becomes confidently wrong; regime shifts are caught by the data-drift test.
- Expected replay score: Brier skill marks = 2 x clamp(1 - M/B): about 0.04 of 2 if replay resembles history. Marks for valid timely predictions (4) are independent of skill.

## Live-IP readiness and incoming-data handling (v6)
**Why:** the instructor gives only a URL/IP, token and session id. The service must reach it by itself, answer every released date, and tell us when the incoming data changes.
- **URL:** `host:port` without a scheme, or with spaces, silently never connected. The client now normalises it. A poll failure (unreachable, 401, 5xx) is recorded once per change with its reason in `POLL_FAILED`, and the listener keeps polling and recovers by itself.
- **Retry-After:** seconds or HTTP-date, capped at 30 s, for 429 and 503. Any other non-terminal status is retried with the same payload (401/403/409/422 are terminal).
- **Restated history:** if the snapshot gives different OHLCV values for a date we already hold, the snapshot wins (spec) and the agent now reports it (`VALIDATE` outcome `RESTATED`, `restated_rows`, `restated_dates`), counts it (`nvda_data_quality_changes_total{kind="restated"}`), alerts (`DataQualityChanged` to Slack) and requests a retrain on the corrected history. The same revision arriving again is not reported twice.
- **Suspicious bars:** a new single-day jump over 42% or a gap over 10 days is counted once when it arrives (not on every later event) and alerts the same way. The bar is kept, not dropped.
- **Missing as_of bar:** now counts as a validation failure (the metric and the `VALIDATE FAIL` outcome), not just an abstention.
- **Training data:** every retrain trains on the merged history, which already contains the incoming snapshot. Triggers: new drift alert, blocked-and-resumed attempts, every 20 events while drift persists, restated history.
- **Verified:** 189 unit tests; `scripts/verify_remote.py` (13 scenarios) against a mock on the host reached by LAN IP: instructor down at boot, auto-recovery, five releases, malformed bar, 503 retries, volume shift (restated + drift + retrain + gate), container restart mid-session, all five alert types, Slack delivery, FINISHED.
- **Limit:** tested only against our mock of the contract. If the server releases dates faster than `poll_seconds`, intermediate events are missed (nothing in the contract lets us fetch a past event).

## Dataset versions for drift testing (v7)
`scripts/drift_versions.py` builds 11 deterministic versions of the real series (`data/drift/*.csv`, hashes in `manifest.json`). Each applies ONE known change to the last 120 bars, starting 30 bars into the replay window, and states in the code whether it must be detected. The check releases bars one at a time (like a replay) and records the first detection and any alarm before the change; `--e2e` replays every version through the whole agent.

| version | change | data drift | delay after change |
|---|---|---|---|
| v00 control | none | no | - |
| v01 / v03 | volume x30 / volume x0.05 | yes | 23 bars |
| v02 | volume ramp 1x to 10x | yes | 33 bars |
| v04 | volatility x3 | yes | 57 bars |
| v05 | volatility x0.3 | yes | 24 bars |
| v06 / v07 | +3% / +1% extra daily return | yes | 13 / 24 bars |
| v07b | +0.3% extra daily return | no (inside normal noise, by design) | - |
| v08 | one-day 2x price jump | no, warning only | - |
| v09 | 12 malformed rows | no, validation failures | - |

End to end (119 events per version): every event got an accepted prediction; drifting versions raised drift, requested retrains (2 to 4) and recorded gate outcomes; the control and v07b had no retrain; v09 gave 12 justified abstentions and 85 `VALIDATE FAIL` events and no drift, as the spec requires (malformed data is a quality issue, not drift).
**Limits:** detection needs the 30-bar window to fill, so delay is 13 to 57 bars; a small slow shift (v07b) is deliberately ignored because the thresholds were set for zero false alarms on 5 years of real data (peak statistic on the clean control is 0.575 against thresholds of 0.40/0.65/0.75).

## Connect page for the instructor (v8)
**Why:** the instructor may only have a URL. A page with one box lets them paste it and start the pipeline with no command line, using the token already in `.env`.
**Design:** `GET /` (static HTML, no external resources), `GET /ui/state` (read-only, safe fields), `POST /connect`. `Agent.connect_replay` swaps the client under the agent lock, clears stale poll/settle flags and starts a fresh poll loop; the old loop stops at once because the wait between polls is interruptible.
**Why it is guarded:** the app can be public (tunnel or cloud IP), and `/connect` makes the agent send the bearer token to whatever URL it is given. Without guards anyone who found the address could collect the token or hijack the session. So: off unless `UI_CONNECT=1`; locked after the first accepted prediction of the run; loopback, link-local, unspecified, `localhost`, non-http schemes and bad ports rejected; URL credentials stripped; the token never appears in any response, log or evidence file (tested).
**Verified:** 19 test cases (`tests/test_ui_connect.py`): page content, rejected URLs, no leaks, correcting a wrong URL, and a full run after connect (dates advance, one accepted prediction each, volume shift gives restated history, drift, retrain and gate decision, evidence delivered, then locked).
**Not verified:** a browser session by a real person, and the page against the real instructor server.
