"""TensorBoard telemetry sink: a run's metrics and system samples as TensorBoard event files.

Event files go to results/tensorboard/<group>/<experiment_id>/<method>/<version>, the run folder of
the `tensorboard` results category, whichever runner trained the run.
"""
import json
import math


def create_sink(settings, context):
    log_dir = (context.results_dir / "tensorboard" / context.group / context.experiment_id
               / context.method.replace("/", "_") / context.version_dir.name)
    return TensorBoardSink(log_dir)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class TensorBoardSink:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.writer = None
        self.step = 0

    def start(self, rec):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(str(self.log_dir))
        config = rec.get("config") or {}
        if config:
            self.writer.add_text("config", "```json\n" + json.dumps(config, indent=2, default=str) + "\n```", 0)

    def write(self, rec):
        if self.writer is None:
            return
        kind = rec.get("type")
        if kind == "metrics":
            self.step = int(rec.get("step") or self.step)
            for key, value in (rec.get("data") or {}).items():
                if _number(value):
                    self.writer.add_scalar(key, value, self.step, walltime=rec.get("t"))
        elif kind == "system":
            for key, value in (rec.get("data") or {}).items():
                if _number(value):
                    self.writer.add_scalar(f"system/{key}", value, self.step, walltime=rec.get("t"))

    def finish(self, rec):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
