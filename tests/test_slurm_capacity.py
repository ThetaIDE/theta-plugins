"""site.max_running_jobs: hold experiment jobs past the limit, release them as jobs finish."""
import subprocess
from types import SimpleNamespace

import pytest
from package_fixtures import package_module

capacity = package_module("slurm", "capacity.py")


class Queue:
    """A fake squeue/scontrol: lines of 'id|state|reason|comment'."""

    def __init__(self, lines):
        self.lines, self.released = lines, []

    def __call__(self, command, **_):
        if command[0] == "squeue":
            return SimpleNamespace(stdout="\n".join(self.lines) + "\n", returncode=0)
        assert command[:2] == ["scontrol", "release"]
        self.released += [int(job) for job in command[2].split(",")]
        return SimpleNamespace(stdout="", returncode=0)


def theta(job, state, reason="None"):
    return f"{job}|{state}|{reason}|theta:project:{job}"


def test_room_counts_only_experiment_jobs_running_or_waiting_for_a_node(monkeypatch):
    queue = Queue([theta(1, "RUNNING"), theta(2, "RUNNING"), theta(3, "PENDING", "Resources"),
                   theta(4, "PENDING", "JobHeldUser"), "5|RUNNING|None|", "6|RUNNING|None|(null)"])
    monkeypatch.setattr(subprocess, "run", queue)
    assert capacity.fill(4) == 0          # three occupy; the held job takes the last place
    assert queue.released == [4]


def test_a_finishing_job_releases_the_oldest_held_jobs_that_fit(monkeypatch):
    queue = Queue([theta(10, "RUNNING"), theta(11, "RUNNING"),
                   theta(14, "PENDING", "JobHeldUser"), theta(12, "PENDING", "JobHeldUser"),
                   theta(13, "PENDING", "JobHeldUser")])
    monkeypatch.setattr(subprocess, "run", queue)
    assert capacity.fill(3, finishing=10) == 0
    assert queue.released == [12, 13]


def test_a_full_queue_releases_nothing_and_reports_no_room(monkeypatch):
    queue = Queue([theta(job, "RUNNING") for job in range(10)] + [theta(20, "PENDING", "JobHeldUser")])
    monkeypatch.setattr(subprocess, "run", queue)
    assert capacity.fill(10) == 0
    assert queue.released == []
    # Hand-taken nodes never count: with the same experiment jobs the room is unchanged.
    queue.lines += ["30|RUNNING|None|", "31|RUNNING|None|"]
    assert capacity.fill(11) == 0 and queue.released == [20]


@pytest.mark.parametrize("value", [0, -2, 2.5, "8", True])
def test_the_limit_must_be_a_positive_integer(value):
    with pytest.raises(Exception, match="max_running_jobs"):
        capacity.limit({"max_running_jobs": value})
    assert capacity.limit({}) is None and capacity.limit({"max_running_jobs": 10}) == 10


def test_the_lock_file_lives_in_the_control_root(tmp_path):
    with capacity.lock(tmp_path):
        assert (tmp_path / ".thetaide" / "running-jobs.lock").is_file()
