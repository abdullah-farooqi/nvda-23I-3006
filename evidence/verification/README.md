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
