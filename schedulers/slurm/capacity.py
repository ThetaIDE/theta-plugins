"""site.max_running_jobs: at most this many Theta experiment jobs hold or wait for a node at once.

A job submitted past the limit is submitted with ``--hold``: Slurm keeps it pending at zero priority
until it is released. As each experiment job's run supervisor finishes, it releases the oldest held
jobs that fit under the limit; a new submission does the same before deciding whether to hold.

Only Theta experiment jobs count (Slurm comment ``theta:...``). Nodes the user takes by hand
and a launch's submit job neither count nor wait. Counting and releasing hold a
lock file in the control root, so two jobs finishing at once cannot release into the same room.
"""
import fcntl
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

HELD = 'JobHeldUser'
OCCUPYING = {'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'RESIZING'}


def limit(site):
    value = (site or {}).get('max_running_jobs')
    if value is None:
        return None
    if type(value) is not int or value < 1:
        from src.app.api.errors import ConfigurationError
        raise ConfigurationError('site.max_running_jobs must be a positive integer')
    return value


@contextmanager
def lock(root):
    path = Path(root) / '.thetaide' / 'running-jobs.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def experiment_jobs():
    """(job id, state, reason) of the user's Theta experiment jobs in the queue."""
    result = subprocess.run(['squeue', '--noheader', '--user', str(os.getuid()), '--format=%i|%T|%r|%k'],
                            capture_output=True, text=True, timeout=20, check=True)
    jobs = []
    for line in result.stdout.splitlines():
        parts = line.split('|', 3)
        if len(parts) == 4 and parts[3].strip().startswith('theta:') and parts[0].strip().isdigit():
            jobs.append((int(parts[0]), parts[1].strip(), parts[2].strip()))
    return jobs


def fill(cap, *, finishing=None):
    """Release the oldest held jobs that fit under ``cap``; return the room left.

    ``finishing`` is the job calling at its end: it still shows as running but is about to free its node.
    """
    jobs = experiment_jobs()
    held = sorted(job for job, state, reason in jobs if state == 'PENDING' and reason == HELD)
    active = sum(1 for job, state, reason in jobs if job != finishing
                 and (state in OCCUPYING or (state == 'PENDING' and reason != HELD)))
    room = cap - active
    released = held[:max(0, room)]
    if released:
        subprocess.run(['scontrol', 'release', ','.join(map(str, released))],
                       capture_output=True, text=True, timeout=20, check=True)
    return room - len(released)
