"""Produce the lineage evidence: initial run on DVC snapshot v1, retrain on snapshot v2, each gated.
Run: PYTHONPATH=src python scripts/mlflow_runs.py   (writes ./evidence)"""
import os, sys, shutil, subprocess, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
ev = root / "evidence"
for f in ev.glob("*") if ev.exists() else []:        # regenerate lineage only; keep evidence/verification (screenshots) and replay exports
    if f.name not in ("verification", "replay", "slack_delivery.txt"):
        shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
ROLL = os.getenv("ROLL_NO", "23I-3006")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{ev}/mlflow.db"
ev.mkdir(exist_ok=True)
sys.path.insert(0, str(root / 'src'))
from nvda.agent import Agent

def snap(tag, d):
    """Materialise a DVC snapshot (csv + its .dvc pointer) from git tag via dvc get."""
    sh = lambda *c: subprocess.run(c, cwd=root, capture_output=True, check=True)
    sh("dvc", "get", ".", "data/nvda.csv", "--rev", tag, "-o", str(d / "nvda.csv"))
    (d / "nvda.csv.dvc").write_bytes(sh("git", "show", f"{tag}:data/nvda.csv.dvc").stdout)
    return str(d / "nvda.csv")

with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
    p1, p2 = snap("data-v1", Path(t1)), snap("data-v2", Path(t2))
    a = Agent(ROLL, "offline", p1, ev)                  # boot trains + promotes initial model on v1
    print("initial:", a.s["model"]["version"], a.s["model"]["data_sha256"][:12])
    b = Agent(ROLL, "offline", p2, ev)                  # reload serving model
    print("retrain on v2 promoted:", b.retrain("data-v2"), b.s["model"]["version"])
