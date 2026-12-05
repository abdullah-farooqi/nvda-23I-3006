"""Make a fresh clone runnable: the CSV is DVC-tracked (not in git), so restore it, verified by md5, from the packaged DVC store."""
import hashlib, re, shutil, tempfile
from pathlib import Path


def resolve(path, store="/dvcstore"):
    p = Path(path)
    if p.exists():
        return str(p)
    pointer = Path(str(p) + ".dvc")
    m = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text()) if pointer.exists() else None
    if m:
        h = m.group(1)
        src = Path(store) / "files" / "md5" / h[:2] / h[2:]
        if src.exists() and hashlib.md5(src.read_bytes()).hexdigest() == h:       # integrity: never train on a corrupted copy
            out = Path(tempfile.gettempdir()) / "nvda_restored" / p.name
            out.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, out)
            shutil.copyfile(pointer, str(out) + ".dvc")                            # keeps the dvc md5 in MLflow params
            return str(out)
    raise SystemExit(f"dataset {path} not found and could not be restored from the DVC store {store}: run `dvc pull` or mount the CSV")
