"""The sink in a real Theta run: Theta finds the linked package, and W&B records the run offline."""
import json

import pytest
from conftest import PACKAGE

from src.app import telemetry
from src.app.components.development import ComponentDevelopment
from src.app.workspace import WorkspacePaths, create_identity


@pytest.fixture
def paths(tmp_path, monkeypatch):
    create_identity(tmp_path / "ws")
    monkeypatch.setenv("THETA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("WANDB_MODE", "offline")
    paths = WorkspacePaths(tmp_path / "ws")
    ComponentDevelopment(paths).link(PACKAGE)
    return paths


def test_the_package_passes_the_installer_checks():
    assert ComponentDevelopment.check(PACKAGE)["problems"] == []


def test_a_run_becomes_an_offline_wandb_run(paths):
    version_dir = paths.results / "logs/g/e/ppo/version_0"
    run = telemetry.init("g", "e", "ppo", version_dir=version_dir, system_interval=0, config={
        "group": "g", "experiment_id": "e", "seed": 3,
        "telemetry": {"sinks": {"wandb": {"mode": "offline", "project": "theta-tests", "tags": ["t"]}}}})
    for step in range(3):
        run.log({"eval/reward": float(step), "note": "not a number"}, step=step)
    run.finish()
    record = json.loads((version_dir / "wandb.json").read_text())
    assert record["mode"] == "offline" and record["project"] == "theta-tests" and record["id"]
    offline = list((version_dir / "wandb").glob(f"offline-run-*-{record['id']}"))
    assert len(offline) == 1 and (offline[0] / f"run-{record['id']}.wandb").stat().st_size > 0


def test_a_sweep_trial_is_named_and_typed_as_one(paths, monkeypatch):
    version_dir = paths.results / "logs/g/e/ppo/sweeps/s/trial_4/version_0"
    captured = {}
    import wandb

    def init(**kwargs):
        captured.update(kwargs)
        return wandb.init(**{**kwargs, "mode": "disabled"})

    monkeypatch.setattr(wandb, "init", init)
    run = telemetry.init("g", "e", "ppo", version_dir=version_dir, system_interval=0, config={
        "group": "g", "experiment_id": "e", "seed": 1,
        "theta_tuning": {"study_name": "s", "trial_number": 4},
        "telemetry": {"sinks": {"wandb": {}}}})
    run.finish()
    assert captured["name"] == "ppo-trial_4-version_0" and captured["job_type"] == "trial"
    assert captured["project"] == "g" and captured["group"] == "e"
    assert captured["config"]["theta"]["trial"] == {"study": "s", "number": 4}
