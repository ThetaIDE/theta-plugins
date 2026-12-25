"""Tools this plugin adds beside the generated IDE set: whole metric curves for dashboards.

get_run_metrics keeps a dozen points per metric, enough for a model to judge a curve's shape. A chart needs the
curve itself, so get_metric_series returns each metric bucketed to about the requested number of points, with
every bucket's mean, minimum and maximum: spikes and NaNs survive the downsampling.

These tools are not in ide_tools (generated from the AI Assistant plugin; never edit it). Their results can be
larger than the IDE set's 12 000-character cap, so ToolHost runs them itself.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .ide_tools.tools import Tool, ToolError

MAX_RUNS = 8
MAX_METRICS = 64
MAX_POINTS = 2000
DEFAULT_POINTS = 300


def _number(value: float) -> float | None:
    """JSON has no NaN or inf: they become null, and the bucket's `bad` count says so."""
    return float(f"{value:.6g}") if math.isfinite(value) else None


def bucket(steps: list[Any], values: list[Any], points: int) -> dict[str, Any]:
    """One metric as at most `points` buckets of consecutive samples: step (the bucket's last), mean, min, max."""
    pairs: list[tuple[float, float]] = []
    for i, (s, v) in enumerate(zip(steps, values)):
        if v is None:
            continue
        try:
            pairs.append((float(s) if s is not None else float(i), float(v)))
        except (TypeError, ValueError):
            continue
    out: dict[str, Any] = {"count": len(pairs), "step": [], "mean": [], "min": [], "max": []}
    nonfinite = 0
    if not pairs:
        out["nonfinite"] = 0
        return out
    size = max(1, math.ceil(len(pairs) / max(2, points)))
    for start in range(0, len(pairs), size):
        chunk = pairs[start : start + size]
        finite = [v for _s, v in chunk if math.isfinite(v)]
        nonfinite += len(chunk) - len(finite)
        out["step"].append(_number(chunk[-1][0]))
        if finite:
            out["mean"].append(_number(sum(finite) / len(finite)))
            out["min"].append(_number(min(finite)))
            out["max"].append(_number(max(finite)))
        else:
            out["mean"].append(None)
            out["min"].append(None)
            out["max"].append(None)
    out["nonfinite"] = nonfinite
    last = next((v for _s, v in reversed(pairs) if math.isfinite(v)), None)
    out["last"] = _number(last) if last is not None else None
    out["last_step"] = _number(pairs[-1][0])
    return out


def series_tools(bridge: Any, resolve: Callable[[str], str]) -> list[Tool]:
    def get_metric_series(run_ids: list[str] | None = None, metrics: list[str] | None = None,
                          points: int = DEFAULT_POINTS) -> dict:
        ids = [resolve(r) for r in (run_ids or ["selected"])[:MAX_RUNS]]
        points = max(10, min(int(points), MAX_POINTS))
        runs = []
        for rid in ids:
            data = bridge.run_metrics(rid)
            names = sorted(data)
            chosen = [n for n in names if not metrics or any(f in n for f in metrics)][:MAX_METRICS]
            runs.append({
                "run_id": rid,
                "available": names,
                "metrics": {n: bucket(*data[n], points) for n in chosen},
            })
        return {"points": points, "runs": runs}

    return [
        Tool(
            "get_metric_series",
            "Whole metric curves of 1-8 runs for charts: each metric bucketed to about `points` points with the "
            "mean, min and max of every bucket (NaN/inf become null and are counted). Use get_run_metrics for a "
            "summary instead.",
            {
                "type": "object",
                "properties": {
                    "run_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Run ids (or 'selected'/'latest'); default the selected run.",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Substrings of metric names, e.g. ['reward']. Omit for all (at most 64).",
                    },
                    "points": {"type": "integer", "description": f"Buckets per metric, 10-{MAX_POINTS} (default {DEFAULT_POINTS})."},
                },
                "required": [],
            },
            get_metric_series,
        )
    ]


def resolver(bridge: Any) -> Callable[[str], str]:
    """The same run references as the IDE tools: an id, 'selected' or 'latest'."""

    def resolve(run_id: str) -> str:
        ref = (run_id or "").strip()
        if ref in ("", "selected", "current"):
            ref = bridge.snapshot().get("selected_run") or "latest"
        runs = bridge.runs()
        if ref == "latest":
            if not runs:
                raise ToolError("There are no runs in this workspace yet.")
            return runs[0]["id"]
        if not any(r["id"] == ref for r in runs):
            raise ToolError(f"No run with id {ref!r}. Call list_runs to see valid ids.")
        return ref

    return resolve
