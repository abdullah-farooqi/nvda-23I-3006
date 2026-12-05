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
