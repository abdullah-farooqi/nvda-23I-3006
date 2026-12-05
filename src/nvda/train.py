"""make train: (re)train on DATASET_PATH, gate against the serving model, promote or reject."""
from .api import build_agent

a = build_agent()
print("promoted" if a.retrain("manual", initial=a.model is None) else "not promoted", a.s["model"])
