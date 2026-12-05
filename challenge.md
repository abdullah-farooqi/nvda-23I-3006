# Individualized engineering exercise and evidence

Student: 23I-3006. Repository: https://github.com/abdullah-farooqi/nvda-23I-3006

## 1. The issued exercise

The individualized exercise text has not been issued to me yet and is not reproduced here. When it is handed out, paste it below this line and answer it in section 5. I have not invented an exercise.

> (exercise text goes here)

The exercise is described as a diagnosis and verification task against my own work. Sections 2 to 4 are that diagnosis for the whole project so far: every defect I found in my own pipeline, how I found it, how I fixed it, and what proves the fix. Everything below can be checked from the commit hashes and files named.

## 2. How I diagnosed and verified

I used five layers, each catching things the previous one missed.

1. Unit and fuzz tests (`tests/`, 204 tests, all passing: `PYTHONPATH=src pytest tests`, or `make test` in the container). Each bug fix has a regression test that fails without the fix. I checked this by temporarily reverting fixes (mutation checks) and confirming the tests turned red.
2. A walk-forward backtest on the real data (`scripts/backtest.py`, result in `evidence/verification/backtest.json`) to find out whether the predictions are good and whether the drift detector raises false alarms.
3. A live replay rig: a mock of the instructor API plus the real Docker stack (`compose.test.yaml`, `scripts/mock_server.py`, `scripts/verify_replay.py`, 17 scenarios, report in `evidence/verification/replay_report.json`).
4. A remote-style run: the mock on the host, reached by the container over the LAN IP, with no manual triggers on the app (`compose.remote.yaml`, `scripts/verify_remote.py`, 13 scenarios, `evidence/verification/remote_report.json`).
5. A fresh-clone deployment test, and screenshots of Grafana, Prometheus, Alertmanager and the public URL (`evidence/verification/`).

## 3. Defects found and how they were resolved

Each row: what was wrong, how it showed up, the fix, and the proof.

| # | Defect | How found | Fix (commit) | Proof |
|---|---|---|---|---|
| 1 | One global drift threshold raised an alarm on about half of normal history. | Walk-forward over real history. | Per-feature KS thresholds and a 250-bar reference window (c339854). | 0 alarms in 1,109 real-history checks. |
| 2 | The quality gate scored the refit model on its own training data, so it could never reject. | Reviewing the gate against the holdout. | Gate scores a model that excluded the holdout; stronger regularisation; tolerance for the first model (8247f0e). | Gate tests; live candidate 0.2455 vs serving 0.2449 was rejected. |
| 3 | The validator crashed on non-dict rows and unhashable dates, and accepted volume 1e30, lenient dates and future rows. | Fuzzing with hostile input. | Rewrote `data.py` as strict filtering that never raises and never repairs (1229ff7). | 43 filter tests, 400 random hostile inputs never raise. |
| 4 | A terminal submit error (401, 403, 409, 422) was re-sent on every poll tick. | Edge-case tests of the submit path. | A `failed` map and `_give_up`; only 429, 503 and transport errors retry (a966cc0). | `test_terminal_submit_error_sent_once_across_poll_ticks`. |
| 5 | A 200 response without `receipt_id` was counted as accepted. | Contract review. | Receipt required (a966cc0). | `test_200_without_receipt_is_not_accepted`. |
| 6 | Non-dict session or bars bodies, and NaN in evidence details, crashed or produced bad submissions. | Hostile-server tests. | Guarded parsing, `jsonable` for NaN and numpy values, an exception safety net that turns any pipeline error into a justified abstention (a966cc0). | Edge-case tests. |
| 7 | A model trained past `as_of` could serve an earlier event when replay starts before the dev CSV ends (future leakage). | Reasoning about replay start. | Leak guard: such a model is replaced before predicting (a966cc0). | Per-prediction check that `trained_through <= as_of` over 121 events. |
| 8 | When the snapshot's newest bar was not `as_of`, the agent predicted on stale history. | Live scenario with a dropped last bar. | Abstain `INVALID_DATA` (28cb1a9, tightened in a966cc0). | `test_snapshot_missing_latest_bar_abstains_not_stale_prediction`. |
| 9 | Performance drift compared the model with a baseline that already knew the window's answers: 8.3% false alarms on normal data. | Backtest of the drift check. | Causal baseline built only from earlier labels (25e299f). | False alarms 8.3% to 0% on real data; a confidently wrong model is still flagged. |
| 10 | My fix for 9 broke the Brier gauge (rows had 3 fields, the gauge unpacked 2); the safety net hid it as abstentions. | Three contract tests failed. | Index fields instead of unpacking (25e299f). | Suite green; safety net behaved as designed. |
| 11 | A fresh clone has no `data/nvda.csv` (it is DVC-tracked), so `docker compose up --build -d` from the repo would crash. | Reviewing the deployment path for an evaluator. | `dataset.resolve` restores the CSV from the committed DVC store with a hash check (cbf2e5a). | A real clone, with the CSV absent, reached `/ready`; 14 deploy tests. |
| 12 | Prometheus, Alertmanager and Grafana were exposed on every network interface (the Alertmanager UI can silence alerts). | Deployment audit. | Bound to 127.0.0.1; healthchecks and log limits added (cbf2e5a). | `test_monitoring_ports_not_exposed_to_the_network`. |
| 13 | MLflow artifacts went to the container's `/app/mlruns`, not the persistent volume; the lineage script wrote roll number `ROLL`; the script also deleted the whole `evidence/` folder, screenshots included. | Review of the stored runs. | Artifacts under `evidence/mlartifacts`; real roll number; the script spares `verification/` (66076fb). | Regenerated runs; `test_make_train_stops_app_first_and_lineage_script_spares_screenshots`. |
| 14 | A snapshot missing the `as_of` bar abstained but logged `VALIDATE OK` and did not count a failure. | Review. | Counted as a validation failure (66076fb). | `test_missing_as_of_bar_counts_as_validation_failure`; reverting the fix makes it fail. |
| 15 | `make train` while the app runs started a second writer on the shared evidence volume. | Review. | Makefile stops the app first and restarts it after (66076fb). | Makefile test. |
| 16 | CI skipped the real-data tests because the CSV is absent there. | Reading the CI log. | Tests restore the CSV from the DVC store (66076fb). | 0 skipped locally; CI green. |
| 17 | `scripts/public_url.sh` failed under `set -u` when an optional variable was unset (reported by the user). | User ran it. | Defaulted the variable (f46a63f). | Syntax and guard test. |
| 18 | An instructor URL typed as `host:port` (no scheme) or with a stray space never connected and failed silently forever. | Probing the client with realistic inputs. | Client normalises the URL; the first poll failure and its reason are recorded once, and polling recovers on its own (f730910). | Tests for both, including recovery after the server appears. |
| 19 | Slack messages had raw numbers (`1.0133405406062004 bad rows`), no severity and no student identity. | Reading the real Slack messages. | Rounded values, severity, a next-step line, and the roll number injected at container start (f730910). | Config validated; delivery with 0 failures. |
| 20 | History restated by the server (changed volumes in bars already held) was overwritten silently: no report, no alert, no retrain on the corrected data. | Reading the spec's "snapshot is authoritative" against the code. | `VALIDATE` outcome `RESTATED`, a counter and a `DataQualityChanged` Slack alert, and a retrain on the corrected history; HTTP-date `Retry-After` parsed (5844155). | Unit tests; remote-style run scenarios R5 to R7; reverting the trigger makes the test fail. |

Test-rig lessons that were my mistakes, not product bugs: a stale Docker image (the rig now mounts `./src`), an alert rule not loaded because Prometheus was not restarted, a scenario that restarted the app before Prometheus could scrape its counters, and a script that released five dates faster than the poll interval. I fixed each rig and re-ran from clean state.

## 4. Why the predictions look weak, and what I did about it

The backtest on 758 out-of-sample days gives Brier 0.2472 for the model against 0.2476 for predicting the long-run UP rate and 0.2500 for always 0.5. Accuracy is 55.3% against a 56.1% share of up-days; the model predicts UP on 98% of days, with probabilities between 0.48 and 0.60. A more flexible model (C=1) is worse (Brier 0.2562). My conclusion is that next-day direction of one stock is close to noise for these features, and the correctly regularised model behaves as a base-rate predictor. I chose to keep the strong shrinkage because it minimises the scored Brier, and to say so openly in `DECISIONS.md` rather than tune for a flattering number. I expect only a small share of the skill marks and none of the correctness or reliability marks to depend on it.

Drift detection was checked on 11 labelled dataset versions (`scripts/drift_versions.py`, `data/drift/`, `evidence/verification/drift_versions.json`). Volume step, ramp and collapse, volatility up and down, and large return drift are all detected 13 to 57 bars after the change, with retrains requested and a gate decision recorded. The clean control and a +0.3% per day shift are not flagged, a single 2x price jump gives a warning and not drift, and malformed rows give validation failures and justified abstentions and never drift. Limits: detection needs the 30-bar window to fill, and the thresholds are tuned for zero false alarms on five years of one stock.

## 5. Response to the issued exercise

(To be written once the exercise is issued. It should name the commands run, their outputs and the commit SHAs, in the same style as section 3.)

## 6. Delivery checks

- GitHub Actions on `main`: tests passed and the image job pushed `ghcr.io/abdullah-farooqi/nvda-23i-3006` with the tags `sha-<commit>`, `v1.N` and `latest` (checked from the run log, run 47498821590 for commit f730910). The package page and its visibility for the instructor still need a manual look.
- Not verified: behaviour against the real instructor API (only my mock of the contract), a Kubernetes run, and anything on an EC2 instance.
