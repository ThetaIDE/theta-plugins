"""ThetaIDE's tools without a window, for the ThetaIDE daemon (`python -m frontend.daemon`).

This module is the plugin's `headless` capability (see .theta_component.json and ThetaIDE's
docs/reference/HEADLESS_PLUGINS.md): the daemon finds it in the plugin's manifest, adds its options with
`HeadlessServer.add_arguments`, and builds it with the session and the parsed options.

The daemon builds a HeadlessSession (ThetaIDE's frontend/headless_session.py: runs, validation and the job runner
without a window) and hands it to `HeadlessServer`, which adds what this plugin adds to a window: the MCP server,
the agents' config files, and the announcement through which ThetaIDE's TUI finds it. With no window to show a
dialog, changes wait in the server's ApprovalBroker until the TUI approves or rejects them.

By default the daemon uses the fixed address (port 47321, the token in the user's config folder), so agents
started in any terminal reach it through their user-wide config.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import capped_wait, harnesses, project_config
from .host import ToolHost
from .server import ApprovalBroker, MCPServer

DAEMON_INSTRUCTIONS_NOTE = (
    " This server runs without a ThetaIDE window: changes wait for approval in ThetaIDE's TUI (theta-tui), and "
    "nothing is 'selected' until select_experiment or launch_experiment names an experiment."
)


class HeadlessServer:
    @staticmethod
    def add_arguments(parser) -> None:
        """This plugin's options on the daemon's command line."""
        parser.add_argument("--port", type=int, help="listen here instead of the fixed address (0: any free port)")
        parser.add_argument("--agent", action="append", dest="agents",
                            help="configure this agent for the fixed address (default: claude); repeatable")

    def __init__(
        self,
        session: Any,
        workspace: Path,
        data_dir: Path,
        *,
        port: int | None = None,
        agents: list[str] | None = None,
        token_folder: Path | None = None,
        home: Path | None = None,
        log: Callable[[str], None] = print,
        on_shutdown: Callable[[], None] | None = None,
        options: Any = None,
    ):
        if options is not None:  # the daemon's parsed command line (add_arguments)
            port = getattr(options, "port", port)
            agents = getattr(options, "agents", agents)
        self.session = session
        self.workspace = Path(workspace).resolve()
        self.data_dir = Path(data_dir)
        self.fixed = port is None
        self.port = project_config.FIXED_PORT if port is None else port
        self.agents = list(harnesses.DEFAULT_IDS if agents is None else agents)
        self.token_folder = token_folder or project_config.user_config_dir()
        self.home = home or Path.home()
        self.log = log
        # Asked over HTTP (POST /mcp/shutdown, approver token) to stop: from a server thread, so only flag it.
        self.on_shutdown = on_shutdown
        self.server: MCPServer | None = None
        self.host: ToolHost | None = None
        self.notes: list[str] = []

    def _unwatched(self, entry: dict[str, Any]) -> None:
        """An agent asked for approval and no TUI is open: say so on the console and the desktop."""
        title = f"{entry.get('client')} wants to {entry.get('title') or entry.get('tool')}"
        body = "Approve or reject it in theta-tui. It is rejected after 15 minutes."
        self.log(f"{title}. {body}")
        notify(title, body)

    def start(self) -> MCPServer:
        """Serve the tools. Raises RuntimeError when another ThetaIDE serves this workspace or the port is taken."""
        other = project_config.running_server(self.token_folder, self.workspace)
        if other is not None:
            what = "the ThetaIDE daemon" if other.get("kind") == "daemon" else "a ThetaIDE window"
            raise RuntimeError(f"{what} (process {other.get('pid')}) already serves this workspace at {other.get('url')}.")
        from .server import INSTRUCTIONS

        broker = ApprovalBroker(on_unwatched=self._unwatched)
        self.host = ToolHost(
            self.session,
            self.workspace,
            self.data_dir / "plugins" / "theta_mcp" / "figures",
            status=self.log,
            approver=broker.request,
        )
        token = project_config.fixed_token(self.token_folder) if self.fixed else None
        server = MCPServer(
            self.host.tool_definitions,
            self._call,
            port=self.port,
            token=token,
            instructions=INSTRUCTIONS + DAEMON_INSTRUCTIONS_NOTE,
            approvals=broker,
            on_shutdown=self.on_shutdown,
        )
        try:
            server.start()
        except OSError as exc:
            hint = " A ThetaIDE window with the fixed address may be using it; pass --port 0 for any free port." if self.fixed else ""
            raise RuntimeError(f"The MCP server could not listen on port {self.port}: {exc}.{hint}") from exc
        self.server = server
        project_config.announce(
            self.token_folder, self.workspace, server.url, server.token, kind="daemon", approver_token=server.approver_token
        )
        if self.fixed:
            self.notes = harnesses.configure(self.agents, self.workspace, self.home, harnesses.Target(server.url, server.token))
        else:
            self.notes = [
                "Agents find this server through THETA_MCP_URL and THETA_MCP_TOKEN (it is not on the fixed address):",
                f"  export THETA_MCP_URL={server.url}",
                "  export THETA_MCP_TOKEN=<the token in the server's file in "
                f"{project_config.running_file(self.token_folder, self.workspace).parent}>",
            ]
            # Only here: on the fixed address the agents' entries are user-wide, and a project entry would shadow them.
            self.notes.append(project_config.write_project_config(self.workspace))
        self.notes = [f"MCP server: {server.url}", *self.notes,
                      "Approve agents' changes in ThetaIDE's TUI (theta-tui); its Q stops the daemon."]
        return server

    def _call(self, name: str, arguments: dict[str, Any], who: str) -> dict[str, Any]:
        if self.host is None:
            return {"text": "ThetaIDE's daemon is shutting down.", "is_error": True, "images": []}
        if name == "wait_for_runs":
            arguments = {**arguments, "timeout_minutes": capped_wait(arguments.get("timeout_minutes"))}
        return self.host.call_tool(name, arguments, who)

    def stop(self) -> None:
        if self.host is not None:
            self.host.close()
        if self.server is not None:
            self.server.stop()
            self.server = None
            project_config.withdraw(self.token_folder, self.workspace)
        self.host = None


def notify(title: str, body: str) -> bool:
    """A desktop notification, where the system offers one (notify-send, osascript). False when none was sent."""
    if sys.platform == "darwin" and shutil.which("osascript"):
        script = f"display notification {json_string(body)} with title {json_string(title)}"
        command = ["osascript", "-e", script]
    elif shutil.which("notify-send"):
        command = ["notify-send", "--app-name=ThetaIDE", "--urgency=critical", title, body]
    else:
        return False
    try:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    return True


def json_string(text: str) -> str:
    """A string literal AppleScript reads (its quoting matches JSON's for these characters)."""
    import json

    return json.dumps(text)
