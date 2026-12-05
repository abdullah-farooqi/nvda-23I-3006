# Verification evidence (live Docker stack, replay mode against a local mock of the instructor API)

Taken from the running Compose stack (app, mock API, Prometheus, Alertmanager, Grafana).

| File | What it shows |
|---|---|
| `replay_report.json` | Output of `scripts/verify_replay.py`: 17 scenarios, all passed (listener auto-start, one accepted prediction per event, repeat polls ignored, malformed bar -> INVALID_DATA abstention, 503 retry with same payload, restart keeps state and model, evidence outage does not delay predictions, drift -> retrain -> quality gate -> promote/reject, Slack notification counter up, FINISHED handling). |
| `grafana_dashboard.jpg` | Grafana dashboard "NVDA Market Intelligence": predictions by status, latency p95, submission failures, validation failures, drift flag and statistic, retrains by outcome, serving model, rolling Brier. |
| `prometheus_alerts_firing.jpg` | Prometheus alerts page: DataQualityFailure, DriftDetected and SubmissionFailures firing, AppDown inactive, each triggered by the scenarios above. |
| `prometheus_target_up.jpg` | Prometheus scrape target `app:8000/metrics` is UP. |
| `alertmanager_alerts_routed_to_slack.jpg` | Alertmanager received the three alerts, all routed to the `slack` receiver. |
| `slack_notification_counters.txt` | Alertmanager's own counters for the Slack integration (notifications sent, failures = 0). The Slack channel itself shows the delivered messages. |

Note: the "Serving model" panel can list two versions for up to 5 minutes after the app container is recreated, because Prometheus keeps the old container's series visible for its 5-minute lookback.

## Added in the deep audit
| File | What it shows |
|---|---|
| `backtest.json` | Walk-forward backtest of the production model on the real data: Brier, accuracy, calibration, per-year results, performance-drift false-alarm rate. |
| `pipeline_plan_overview.jpg`, `pipeline_plan_steps_6_to_10.jpg` | The step-by-step pipeline plan page (`docs/plan/index.html`) with what each step does, which abnormal cases were probed, and the proof. |
| AppDown alert | Verified live: stopping the app made `AppDown` pending after about 24 seconds and firing after about 56 seconds, and Alertmanager sent it to Slack. |

## Public URL (Option C)
| File | What it shows |
|---|---|
| `public_url_agent_status.jpg`, `public_url_ready.jpg` | The student API answering over HTTPS through the Cloudflare Quick Tunnel (`/agent/status`, `/ready`). The address is temporary and was shut down after the check. |

## Real-image checks
- `make test` inside the built image, using the mounted development CSV: 154 passed, 0 skipped.
- `make train` inside the built image: trained on the full dataset, ran the quality gate, kept the serving model (candidate did not beat it by the margin).
- Default stack (`docker compose up -d`, no source mounts) on the rebuilt image: app healthy, Prometheus target up, Grafana healthy.

## Remote-style live check (`remote_report.json`)
Mock instructor on the host, app container reaching it by LAN IP, no triggers on the app (`scripts/verify_remote.py`, `compose.remote.yaml`): 13/13 passed. Covers instructor down at boot then auto-recovery, five date releases, malformed bar, 503 retries, volume shift (restated history + drift + retrain + gate), container restart mid-session, `DataQualityFailure`/`DataQualityChanged`/`DriftDetected`/`SubmissionFailures` alerts, Alertmanager to Slack (0 failed) and FINISHED.

## Dataset versions for drift (`drift_versions.json`, `data/drift/`)
11 labelled versions of the dataset (volume step/ramp/collapse, volatility up/down, return drift large/small, price jump, malformed rows, clean control). All behave as documented, see DECISIONS.md section v7. Regenerate and check with `PYTHONPATH=src python scripts/drift_versions.py [--e2e]`.
