"""Telemetry sink: one Weights & Biases run per Theta run.

Settings (all optional; the capability's parameter_schema describes them): project (default: the
run's group), entity, group (default: the experiment ID), name (default: method-version, with the
trial in a sweep), tags, job_type, mode (online, offline or disabled), log_system (default true),
log_checkpoints (default false).

The sink writes ``wandb.json`` (run ID, URL, project, entity, mode) into the run's version folder,
which the W&B panel reads. W&B keeps its own files in ``<version folder>/wandb``.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

RECORD = "wandb.json"


def create_sink(settings, context):
    return WandbSink(dict(settings), context)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _artifact_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "checkpoint"


class WandbSink:
    def __init__(self, settings, context):
        self.settings = settings
        self.context = context
        self.run = None
        self._warned = set()

    def _warn(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            print(f"[wandb] {message}", file=sys.stderr)

    def start(self, rec):
        import wandb

        s, c = self.settings, self.context
        trial = c.trial or {}
        number = trial.get("number")
        name = "-".join(str(part) for part in (c.method, None if number is None else f"trial_{number}",
                                                c.version_dir.name) if part is not None)
        config = dict(c.config or {})
        config["theta"] = {"group": c.group, "experiment_id": c.experiment_id, "method": c.method, "seed": c.seed,
                           "trial": c.trial}
        self.run = wandb.init(
            project=s.get("project") or c.group,
            entity=s.get("entity") or None,
            group=s.get("group") or c.experiment_id,
            name=s.get("name") or name,
            tags=list(s.get("tags") or []),
            job_type=s.get("job_type") or ("trial" if c.trial else None),
            mode=s.get("mode") or "online",
            dir=str(c.version_dir),
            config=config,
            reinit="create_new",
        )
        (c.version_dir / RECORD).write_text(json.dumps({
            "id": self.run.id, "url": self.run.url, "project": self.run.project,
            "entity": self.run.entity, "mode": s.get("mode") or "online",
        }, indent=2) + "\n")

    def write(self, rec):
        if self.run is None:
            return
        kind = rec.get("type")
        if kind == "metrics":
            data = {k: v for k, v in (rec.get("data") or {}).items() if _number(v)}
            if data:
                self.run.log(data, step=rec.get("step"))
        elif kind == "system" and self.settings.get("log_system", True):
            data = {f"system/{k}": v for k, v in (rec.get("data") or {}).items() if _number(v)}
            if data:
                self.run.log(data, commit=False)
        elif kind == "config":
            self.run.config.update(rec.get("config") or {}, allow_val_change=True)
        elif kind == "artifact" and rec.get("kind") == "checkpoint" and self.settings.get("log_checkpoints", False):
            self._upload_checkpoint(rec)

    def _upload_checkpoint(self, rec):
        import wandb

        path = Path(rec.get("path") or "")
        if not path.is_absolute() and os.environ.get("THETA_OUTPUT_ROOT"):
            path = Path(os.environ["THETA_OUTPUT_ROOT"]) / path
        if not path.is_file():
            self._warn("checkpoint", f"checkpoint {rec.get('path')!r} is not a readable file; not uploaded")
            return
        data = rec.get("data") or {}
        artifact = wandb.Artifact(_artifact_name(f"{self.context.method}-{self.run.id}"), type="model",
                                  metadata={k: v for k, v in data.items() if _number(v) or isinstance(v, (str, bool))})
        artifact.add_file(str(path))
        self.run.log_artifact(artifact, aliases=["latest", "best"] if data.get("best") else ["latest"])

    def finish(self, rec):
        if self.run is None:
            return
        for key, value in (rec.get("summary") or {}).items():
            if _number(value) or isinstance(value, str):
                self.run.summary[key] = value
        self.run.summary["theta/status"] = rec.get("status")
        self.run.finish(exit_code=0 if rec.get("status") == "completed" else 1)
        self.run = None
