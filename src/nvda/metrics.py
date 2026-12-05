from prometheus_client import Counter, Gauge, Histogram

PRED = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
for s in ("PREDICTED", "ABSTAINED"):
    PRED.labels(s)
VALID_FAIL = Counter("nvda_data_validation_failures_total", "Snapshots/rows failing validation")
QUALITY = Counter("nvda_data_quality_changes_total", "Incoming data changed: restated history rows, new jumps/gaps", ["kind"])
for s in ("restated", "warning"):
    QUALITY.labels(s)
DRIFT = Gauge("nvda_drift_detected", "1 if drift currently flagged")
RETRAIN = Counter("nvda_model_retrains_total", "Retrain outcomes", ["outcome"])
for s in ("promoted", "rejected", "failed"):
    RETRAIN.labels(s)
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration (excl. polling)")
SUBMIT_FAIL = Counter("nvda_submission_failures_total", "Failed submission attempts")
# extras for the dashboard
DRIFT_STAT = Gauge("nvda_drift_statistic", "Latest worst drift statistic")
MODEL_INFO = Gauge("nvda_model_info", "Serving model", ["version"])
BRIER = Gauge("nvda_rolling_brier", "Brier over matured predictions")
EVIDENCE_FAIL = Counter("nvda_evidence_failures_total", "Failed central evidence deliveries")
