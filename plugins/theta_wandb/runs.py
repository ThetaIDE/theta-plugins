"""What the W&B panel reads and does, without Qt: the runs the sink recorded, the W&B sign-in, and
syncing an offline run."""
from __future__ import annotations

import json
import netrc
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

RECORD = "wandb.json"  # written by sink.py into each run's version folder
DEFAULT_HOST = "https://api.wandb.ai"
RUN_URL = re.compile(r"https?://\S+/runs/[A-Za-z0-9]+")


@dataclass(frozen=True)
class WandbRun:
    record: Path
    group: str
    experiment_id: str
    label: str
    """The run's folders below its experiment: method/version_N, or deeper in a sweep."""
    id: str
    url: str | None
    project: str | None
    entity: str | None
    mode: str

    @property
    def version_dir(self) -> Path:
        return self.record.parent

    @property
    def offline_dir(self) -> Path | None:
        found = sorted((self.version_dir / "wandb").glob(f"offline-run-*-{self.id}"))
        return found[-1] if found else None

    @property
    def synced(self) -> bool:
        folder = self.offline_dir
        return folder is not None and any(folder.glob("*.wandb.synced"))

    @property
    def status(self) -> str:
        if self.mode != "offline":
            return self.mode
        return "offline, synced" if self.synced else "offline"

    @property
    def can_sync(self) -> bool:
        return self.mode == "offline" and self.offline_dir is not None and not self.synced


def find_runs(results: Path, group: str | None = None) -> list[WandbRun]:
    """The runs under ``results/logs`` (only ``group`` when given) that the sink recorded, newest first."""
    logs = Path(results) / "logs"
    base = logs / group if group else logs
    runs = []
    for record in base.rglob(RECORD) if base.is_dir() else ():
        parts = record.parent.relative_to(logs).parts
        if len(parts) < 3 or not record.parent.name.startswith("version_"):
            continue
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        runs.append((record.stat().st_mtime, WandbRun(
            record, parts[0], parts[1], "/".join(parts[2:]), str(data.get("id") or ""), data.get("url") or None,
            data.get("project"), data.get("entity") or None, str(data.get("mode") or "online"))))
    return [run for _, run in sorted(runs, key=lambda item: item[0], reverse=True)]


def signed_in(env=None) -> bool:
    """Whether W&B has an API key here: ``WANDB_API_KEY``, or W&B's entry in the netrc file it writes."""
    env = os.environ if env is None else env
    if env.get("WANDB_API_KEY"):
        return True
    host = urlparse(env.get("WANDB_BASE_URL") or DEFAULT_HOST).hostname
    try:
        return netrc.netrc(env.get("NETRC") or None).authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


def sign_in(key: str) -> None:
    """Check ``key`` with W&B and let W&B save it (in its netrc entry); Theta stores no key."""
    import wandb

    if not wandb.login(key=key.strip(), relogin=True, verify=True, prompt=False):
        raise RuntimeError("W&B did not accept the key")


def sync_command(run: WandbRun) -> list[str]:
    """``python -m wandb sync`` for an offline run, with the Python Theta runs in."""
    if not run.can_sync:
        raise ValueError(f"{run.label} has no offline W&B run to sync")
    return [sys.executable, "-m", "wandb", "sync", str(run.offline_dir)]


def record_url(run: WandbRun, sync_output: str) -> str | None:
    """Save the run URL ``wandb sync`` printed into the run's record, so the panel can open it."""
    match = RUN_URL.search(sync_output)
    if match is None:
        return None
    data = json.loads(run.record.read_text())
    data["url"] = match.group(0)
    run.record.write_text(json.dumps(data, indent=2) + "\n")
    return match.group(0)
