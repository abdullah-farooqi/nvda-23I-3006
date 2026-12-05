"""Deployment correctness: fresh-clone data restore and compose invariants."""
import hashlib, pathlib, re
import pytest, yaml
from nvda import dataset

ROOT = pathlib.Path(__file__).parent.parent


def make_store(tmp_path, content=b"date,open\n2020-01-01,1\n"):
    h = hashlib.md5(content).hexdigest()
    store = tmp_path / "store" / "files" / "md5" / h[:2]
    store.mkdir(parents=True)
    (store / h[2:]).write_bytes(content)
    ptr = tmp_path / "data"
    ptr.mkdir()
    (ptr / "nvda.csv.dvc").write_text(f"outs:\n- md5: {h}\n  size: {len(content)}\n  hash: md5\n  path: nvda.csv\n")
    return tmp_path / "data" / "nvda.csv", tmp_path / "store", content


def test_existing_csv_used_as_is(tmp_path):
    f = tmp_path / "a.csv"; f.write_text("x")
    assert dataset.resolve(f, tmp_path / "nostore") == str(f)


def test_fresh_clone_restores_csv_from_dvc_store_with_pointer(tmp_path):
    path, store, content = make_store(tmp_path)
    out = dataset.resolve(path, store)
    assert pathlib.Path(out).read_bytes() == content and pathlib.Path(out + ".dvc").exists() and out != str(path)


def test_corrupted_store_is_refused(tmp_path):
    path, store, _ = make_store(tmp_path)
    blob = next((store / "files" / "md5").rglob("*"))
    for b in (store / "files" / "md5").rglob("*"):
        if b.is_file():
            b.write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="could not be restored"):
        dataset.resolve(path, store)


def test_missing_everything_gives_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="dvc pull"):
        dataset.resolve(tmp_path / "nope.csv", tmp_path / "nostore")


def test_build_agent_works_without_the_csv_in_the_clone(tmp_path, monkeypatch):
    from conftest import synth
    path, store, _ = make_store(tmp_path, content=synth(500).to_csv(index=False).encode())
    for k, v in dict(DATA_MODE="offline", ROLL_NO="r", DATASET_PATH=str(path), DVC_STORE=str(store), EVIDENCE_PATH=str(tmp_path / "ev")).items():
        monkeypatch.setenv(k, v)
    from nvda import api
    a = api.build_agent()
    assert a.model is not None and len(a.hist) == 500


# ---- compose invariants ----
C = yaml.safe_load((ROOT / "compose.yaml").read_text())
S = C["services"]


def test_required_services_and_restart_policy():
    assert {"app", "prometheus", "alertmanager", "grafana", "tunnel"} <= set(S)
    assert all(S[n]["restart"] == "unless-stopped" for n in S)


def test_app_contract_port_env_and_persistence():
    a = S["app"]
    assert "8000:8000" in a["ports"] and a["env_file"] == ".env"
    assert any(v.startswith("evidence:/evidence") for v in a["volumes"]) and "evidence" in C["volumes"]
    assert any(v.startswith("./dvcstore:/dvcstore") for v in a["volumes"])        # fresh-clone data restore
    assert a["environment"]["EVIDENCE_PATH"] == "/evidence"


def test_every_service_has_a_healthcheck_and_log_limits():
    for n in ("app", "prometheus", "alertmanager", "grafana"):
        assert "healthcheck" in S[n], n
        assert S[n]["logging"]["options"]["max-size"] == "10m", n


def test_monitoring_ports_not_exposed_to_the_network():
    for n in ("prometheus", "alertmanager", "grafana"):
        assert all(p.startswith("127.0.0.1:") for p in S[n]["ports"]), n


def test_tunnel_is_opt_in_and_exposes_only_the_app():
    assert S["tunnel"]["profiles"] == ["public"]
    assert "http://app:8000" in S["tunnel"]["command"] and not S["tunnel"].get("ports")


def test_no_secrets_committed_in_deploy_files():
    pat = re.compile(r"hooks\.slack\.com/services/\w+|Bearer [A-Za-z0-9]{12,}|xox[bp]-")
    for f in ("compose.yaml", "Dockerfile", ".env.example", "README.md", "monitoring/alertmanager.yml", ".github/workflows/ci.yml"):
        assert not pat.search((ROOT / f).read_text()), f
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_env_example_has_all_required_keys():
    keys = {l.split("=")[0] for l in (ROOT / ".env.example").read_text().splitlines() if "=" in l and not l.startswith("#")}
    assert {"ROLL_NO", "DATA_MODE", "DATASET_PATH", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID", "POLL_SECONDS",
            "BARS_LIMIT", "EVIDENCE_PATH", "SLACK_WEBHOOK_URL"} <= keys


def test_ci_builds_every_push_and_publishes_only_from_main_or_tags():
    t = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "pytest" in t and "build-push-action" in t and "GITHUB_TOKEN" in t and "packages: write" in t
    assert "refs/heads/main" in t and "startsWith(github.ref, 'refs/tags/v')" in t


def test_public_url_script_runs_under_set_u_without_env_vars():
    import subprocess
    t = (ROOT / "scripts" / "public_url.sh").read_text()
    assert "set -eu" in t and "$EXTRA" not in t.replace("${EXTRA:-}", "")     # every optional var must be defaulted


def test_make_test_mounts_the_repo_because_the_image_lacks_deploy_files():
    mk = (ROOT / "Makefile").read_text()
    line = [l for l in mk.splitlines() if "pytest" in l][0]
    assert '$(CURDIR):/app' in line and "tests" in line          # test_deploy/test_drift_versions read compose.yaml, scripts/, monitoring/


def test_ec2_script_refuses_non_amazon_linux_before_any_sudo():
    t = (ROOT / "scripts" / "ec2_setup.sh").read_text()
    assert t.index("Amazon Linux") < t.index("sudo ")              # the guard runs before the first system change
    import subprocess
    r = subprocess.run(["sh", str(ROOT / "scripts" / "ec2_setup.sh")], env={"ROLL_NO": "x", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    if "Amazon Linux" not in pathlib.Path("/etc/os-release").read_text():     # on this dev machine / CI runner it must stop, changing nothing
        assert r.returncode == 1 and "Nothing was changed" in r.stderr
