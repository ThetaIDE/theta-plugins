"""Run ThetaIDE's tools for outside agents: on the right thread, and with the user's approval for changes.

The tools themselves are ide_tools (a copy of the AI Assistant's, so both offer the same tools under the same
rules). Requests arrive on the MCP server's threads. Reads that touch the window run on the GUI thread; tools
that wait on the network or on runs (Hub installs, launches, wait_for_runs) stay on the request's thread so the
IDE stays responsive. Anything that changes the workspace or starts compute is previewed first; if the preview
shows it cannot work the agent is told why, otherwise the user approves or rejects it in a dialog naming the agent.
Without a window (the ThetaIDE daemon) an `approver` decides instead, waiting on the request's thread: the server's
ApprovalBroker, answered from ThetaIDE's TUI.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal, pyqtSlot

from .ide_tools.approval import ApprovalDialog, describe_request
from .ide_tools.bridge import WindowBridge
from .ide_tools.chat_types import ToolCall
from .ide_tools.tools import ToolError, ToolRegistry, ToolResult, build_ide_tools
from .series import resolver, series_tools

# The plugin's own read-only tools (series.py) return whole curves: far more than the IDE set's result cap.
MAX_OWN_RESULT_CHARS = 2_000_000

DECLINED = "The user declined this action in ThetaIDE. Do not retry it; ask them what they would like instead."


class MainThreadInvoker(QObject):
    """Run a callable on the thread this object lives in (the GUI thread) and return its result."""

    _call = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.closing = False
        self._call.connect(self._run, Qt.ConnectionType.BlockingQueuedConnection)

    @pyqtSlot(object)
    def _run(self, box: dict) -> None:
        if self.closing:
            box["error"] = RuntimeError("ThetaIDE's MCP server is shutting down.")
            return
        try:
            box["result"] = box["fn"]()
        except BaseException as exc:  # re-raised on the calling thread
            box["error"] = exc

    def invoke(self, fn: Callable[[], Any]) -> Any:
        if QThread.currentThread() is self.thread():
            return fn()
        if self.closing:
            raise RuntimeError("ThetaIDE's MCP server is shutting down.")
        box: dict[str, Any] = {"fn": fn}
        self._call.emit(box)
        if "error" in box:
            raise box["error"]
        return box.get("result")


class ToolHost:
    """The tools, as plain dicts for the server: tool_definitions() and call_tool(name, arguments, who)."""

    def __init__(
        self,
        window: Any,
        workspace: Path,
        figures_dir: Path,
        *,
        status: Callable[[str], None] | None = None,
        tools: ToolRegistry | None = None,
        approver: Callable[..., bool] | None = None,
    ):
        self.window = window
        # request(client=, tool=, title=, summary=, preview=, is_diff=, arguments=) -> bool, called on the
        # request's thread. None: ask with a dialog on the GUI thread.
        self.approver = approver
        self.invoker = MainThreadInvoker()  # created on the GUI thread, so it runs things there
        self.bridge = WindowBridge(window, workspace)
        self.bridge.figures_dir = figures_dir
        self.bridge.on_gui = self.invoker.invoke
        self.bridge.hub.on_gui = self.invoker.invoke
        self.bridge.should_stop = lambda: self.invoker.closing
        self.tools = tools if tools is not None else build_ide_tools(self.bridge)
        own = series_tools(self.bridge, resolver(self.bridge)) if tools is None else []
        self.own = {t.name: t for t in own if self.tools.get(t.name) is None}
        self.status = status or (lambda _text: None)

    def tool_definitions(self) -> list[dict[str, Any]]:
        definitions = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters, "mutating": t.mutating}
            for t in [*self.tools.tools(), *self.own.values()]
        ]
        return [with_wait_cap(d) if d["name"] == "wait_for_runs" else d for d in definitions]

    def call_tool(self, name: str, arguments: dict[str, Any], who: str) -> dict[str, Any]:
        """Run a tool for `who`, from any thread. Returns {text, is_error, images: [[path, caption], ...]}."""
        result = self._call(ToolCall(id="mcp", name=name, arguments=dict(arguments or {})), who)
        if name == "wait_for_runs" and not result.is_error:
            result = ToolResult(explain_early_return(result.content), figures=result.figures)
        return {
            "text": result.content,
            "is_error": result.is_error,
            "images": [[path, caption] for path, caption in result.figures],
        }

    def close(self) -> None:
        """Refuse further GUI work: the window may be going away."""
        self.invoker.closing = True

    # ── Internals ──────────────────────────────────────────────────────────

    def _call(self, call: ToolCall, who: str) -> ToolResult:
        if call.name in self.own:
            try:
                return self.invoker.invoke(lambda: self._own(call))
            except RuntimeError as exc:  # shutting down
                return ToolResult(str(exc), is_error=True)
        try:
            if self.tools.is_mutating(call.name):
                try:
                    preview = self._on_tool_thread(call, self.tools.preview)
                except ToolError as exc:  # it would fail anyway: no need to ask the user
                    return ToolResult(str(exc), is_error=True)
                if not self._approved(call, preview, who):
                    return ToolResult(DECLINED, is_error=True)
            result = self._on_tool_thread(call, self.tools.execute)
        except RuntimeError as exc:  # shutting down
            return ToolResult(str(exc), is_error=True)
        self.invoker.invoke(lambda: self.status(f"{who} used {call.name}"))
        return result

    def _on_tool_thread(self, call: ToolCall, fn: Callable[[ToolCall], Any]) -> Any:
        """Tools that wait (network, installs, runs) stay on the request's thread; the rest run on the GUI's."""
        if self.tools.runs_in_background(call.name):
            return fn(call)
        return self.invoker.invoke(lambda: fn(call))

    def _approved(self, call: ToolCall, preview: str, who: str) -> bool:
        if self.approver is None:
            return bool(self.invoker.invoke(lambda: self.confirm(call, preview, who)))
        current = self.invoker.invoke(lambda: getattr(self.window, "current_experiment", None))
        title, summary, shown, is_diff = describe_request(call.name, call.arguments, preview, who, current)
        approved = bool(self.approver(client=who, tool=call.name, title=title, summary=summary, preview=shown,
                                      is_diff=is_diff, arguments=call.arguments))
        what = call.arguments.get("path") or call.name
        self.invoker.invoke(lambda: self.status(f"{'Approved' if approved else 'Rejected'} {what} for {who}"))
        return approved

    def _own(self, call: ToolCall) -> ToolResult:
        """One of the plugin's own read-only tools, on the GUI thread, with a result as large as it needs."""
        tool = self.own[call.name]
        allowed = set(tool.parameters.get("properties", {}))
        try:
            value = tool.handler(**{k: v for k, v in call.arguments.items() if k in allowed})
        except ToolError as exc:
            return ToolResult(str(exc), is_error=True)
        except Exception as exc:  # a tool bug must not end the session
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
        text = json.dumps(value, separators=(",", ":"), default=str)
        if len(text) > MAX_OWN_RESULT_CHARS:
            return ToolResult("The curves are too large; ask for fewer runs, metrics or points.", is_error=True)
        return ToolResult(text)

    def confirm(self, call: ToolCall, preview: str, who: str) -> bool:
        """Ask the user, on the GUI thread. Outside agents are always asked."""
        current = None
        if call.name == "launch_experiment":
            current = getattr(self.window, "current_experiment", None)
        title, summary, shown, is_diff = describe_request(call.name, call.arguments, preview, who, current)
        parent = self.window if hasattr(self.window, "windowHandle") else None
        dialog = ApprovalDialog(title, summary, shown, is_diff=is_diff, parent=parent, actor=who, self_named=True)
        approved = dialog.exec() == ApprovalDialog.DialogCode.Accepted
        what = call.arguments.get("path") or call.name
        self.status(f"{'Approved' if approved else 'Rejected'} {what} for {who}")
        return approved


# ── wait_for_runs over MCP ─────────────────────────────────────────────────
# The server caps each wait_for_runs call (MAX_WAIT_SECONDS in __init__) because most clients drop a tool call
# after a minute. The shared tool's description promises the window's longer waits, so agents read an early
# return as a stuck run: tell them the truth in the description and in the reply.


def wait_seconds() -> int:
    from . import MAX_WAIT_SECONDS

    return int(MAX_WAIT_SECONDS)


def with_wait_cap(definition: dict[str, Any]) -> dict[str, Any]:
    seconds = wait_seconds()
    schema = json.loads(json.dumps(definition["input_schema"]))
    timeout = schema.get("properties", {}).get("timeout_minutes")
    if isinstance(timeout, dict):
        timeout["description"] = f"How long to wait at most; over MCP each call stops after {seconds} seconds anyway."
    return {
        **definition,
        "input_schema": schema,
        "description": (
            "Wait until runs finish (or fail), then report each one's status and final metric values (per seed, "
            f"with their mean and std, for a run with several). Over MCP one call waits at most {seconds} seconds, "
            "since clients time out tool calls after about a minute: finished: false means the runs are still "
            "going, not stuck. Call it again until finished is true. A run with several seeds trains them one "
            "after another."
        ),
    }


def explain_early_return(text: str) -> str:
    try:
        reply = json.loads(text)
    except ValueError:
        return text
    if not isinstance(reply, dict) or reply.get("finished") is not False:
        return text
    reply["note"] = (
        f"Not finished yet: each call waits at most {wait_seconds()} seconds (MCP clients time out longer calls). "
        "The runs are still going; call wait_for_runs again."
    )
    return json.dumps(reply, indent=1, ensure_ascii=False, default=str)
