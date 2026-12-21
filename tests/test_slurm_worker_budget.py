"""Concurrent seed workers in one Slurm allocation."""
import pytest
from package_fixtures import package_module

from src.app.api.errors import ConfigurationError
from src.app.api.workspace import WorkspacePaths

scheduler = package_module("slurm", "execution.py")


def test_cpu_workers_can_span_methods_in_one_job(tmp_path):
    paths = WorkspacePaths(tmp_path)
    cfg = {
        "site": {"threads_per_worker": 1, "execution": {"runtime": "scratch"}},
        "trainer": {"accelerator": "cpu"},
        "resources": {"cores": 10},
        "variability": {"training_runs": 5, "parallel_runs": 10},
        "methods": {"first": {}, "second": {}, "disabled": {"enabled": False}},
    }
    assert scheduler.validate_allocation(cfg, paths=paths)["cores"] == 10

    cfg["variability"]["parallel_runs"] = 11
    cfg["resources"]["cores"] = 16
    with pytest.raises(ConfigurationError, match="enabled method and seed pairs"):
        scheduler.validate_allocation(cfg, paths=paths)

    cfg["variability"]["parallel_runs"] = 10
    cfg["one_job_per_method"] = True
    with pytest.raises(ConfigurationError, match="number of training seeds"):
        scheduler.validate_allocation(cfg, paths=paths)
