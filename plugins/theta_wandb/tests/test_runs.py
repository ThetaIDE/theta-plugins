"""What the panel reads: the recorded runs, their sync state, and whether W&B has a key."""
import json

from theta_wandb.runs import find_runs, record_url, signed_in, sync_command


def recorded(results, relative, mode="offline", run_id="abc123", url=None):
    version = results / "logs" / relative
    version.mkdir(parents=True)
    (version / "wandb.json").write_text(json.dumps({"id": run_id, "url": url, "project": "p", "entity": "", "mode": mode}))
    offline = version / "wandb" / f"offline-run-20261220_000000-{run_id}"
    offline.mkdir(parents=True)
    (offline / f"run-{run_id}.wandb").write_bytes(b"x")
    return version


def test_runs_are_found_by_group_with_their_sync_state(tmp_path):
    recorded(tmp_path, "g/e/ppo/version_0")
    recorded(tmp_path, "g/e/ppo/sweeps/s/trial_1/version_0", run_id="t1")
    recorded(tmp_path, "other/e/ppo/version_0", mode="online", url="https://wandb.ai/x/p/runs/zz")
    (tmp_path / "logs/g/e/ppo/version_0/wandb/files").mkdir()
    (tmp_path / "logs/g/e/ppo/version_0/wandb/files/wandb.json").write_text("{}")  # W&B's own files are not runs
    runs = find_runs(tmp_path, "g")
    assert sorted(run.label for run in runs) == ["ppo/sweeps/s/trial_1/version_0", "ppo/version_0"]
    run = next(r for r in runs if r.label == "ppo/version_0")
    assert run.status == "offline" and run.can_sync and run.url is None
    assert sync_command(run)[-3:] == ["wandb", "sync", str(run.offline_dir)]
    (run.offline_dir / "run-abc123.wandb.synced").write_text("")
    assert run.status == "offline, synced" and not run.can_sync
    assert len(find_runs(tmp_path)) == 3


def test_a_sync_records_the_run_url(tmp_path):
    version = recorded(tmp_path, "g/e/ppo/version_0")
    run = find_runs(tmp_path, "g")[0]
    output = "Syncing: https://wandb.ai/me/p/runs/abc123 ... done.\n"
    assert record_url(run, output) == "https://wandb.ai/me/p/runs/abc123"
    assert json.loads((version / "wandb.json").read_text())["url"] == "https://wandb.ai/me/p/runs/abc123"
    assert record_url(run, "nothing useful") is None


def test_signed_in_reads_the_key_w_and_b_keeps(tmp_path):
    netrc = tmp_path / "netrc"
    assert not signed_in({"NETRC": str(netrc)})
    assert signed_in({"WANDB_API_KEY": "k"})
    netrc.write_text("machine api.wandb.ai\n  login user\n  password secret\n")
    netrc.chmod(0o600)
    assert signed_in({"NETRC": str(netrc)})
    assert not signed_in({"NETRC": str(netrc), "WANDB_BASE_URL": "https://wandb.example.org"})
