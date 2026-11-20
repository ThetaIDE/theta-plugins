"""A Model Context Protocol server for ThetaIDE's tools, on the standard library only.

It speaks MCP's Streamable HTTP transport (https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)
in its simplest form: the client POSTs one JSON-RPC message to /mcp and gets one JSON reply. Nothing is streamed
back, so GET (the optional server-to-client stream) is refused with 405, as the specification allows.

Beside MCP, GET /mcp/activity long-polls a log of every client's tool calls (who called what, and how it went),
so a dashboard such as ThetaIDE's TUI can show what an agent is doing. It needs the same token.

Without a window (the ThetaIDE daemon), changes are approved through /mcp/approvals instead of a dialog. That
needs a second token, the approver token, which agents are never given: GET lists the pending requests (long-polled),
POST {"id": ..., "approve": true|false} decides one.

Only this machine can reach it, and only with the session's token:
- it listens on 127.0.0.1 alone;
- every request needs `Authorization: Bearer <token>`, a random token made when the server starts;
- the Host header must name the loopback address and an Origin header, if any, must too. A web page in a
  browser therefore cannot call it, even through DNS rebinding.

Nothing here imports Qt. The plugin passes in two callables: one that lists the tools and one that runs a tool,
which may block for as long as the user takes to approve a change in the IDE.
"""

from __future__ import annotations

import base64
import contextlib
import json
import re
import secrets
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Newest first. A client asking for one of these gets it; any other gets the newest.
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "thetaide", "title": "ThetaIDE", "version": "1.0.0"}
ENDPOINT = "/mcp"
ACTIVITY_ENDPOINT = "/mcp/activity"
ACTIVITY_SIZE = 500  # events kept; a reader further behind is told it missed some
MAX_ACTIVITY_WAIT = 25.0  # seconds one /mcp/activity request may wait for news
MAX_LOGGED_TEXT = 300  # characters of an argument or result kept in the log
# GET, ?call=<n>: one recent call's whole arguments and result, for a closer look than the log's clipped preview.
CALL_ENDPOINT = "/mcp/activity/call"
CALLS_KEPT = 100  # recent calls whose whole arguments and results are kept
MAX_KEPT_TEXT = 200_000  # characters of one kept result
APPROVALS_ENDPOINT = "/mcp/approvals"
# POST, approver token: stop the server's process (the daemon). Not offered by a window's server.
SHUTDOWN_ENDPOINT = "/mcp/shutdown"
APPROVAL_TIMEOUT = 15 * 60.0  # seconds a request waits for a decision before it is rejected
APPROVER_GRACE = 10.0  # seconds after its last poll that an approver (the TUI) still counts as watching
MAX_PREVIEW = 200_000  # characters of a change's preview sent to the approver
MAX_BODY = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

INSTRUCTIONS = """\
These tools act on the ThetaIDE workspace the user has open: its training runs, configs, logs, metrics and \
figures. Reading is free. Writing or editing files, launching or stopping runs and installing Hub components \
open an approval dialog in ThetaIDE; if a call comes back declined, do not retry it, ask the user instead. \
Run ids come from list_runs; 'selected' is the run open in the IDE's Training Monitor and 'latest' the newest. \
To compare variants of an experiment, launch_experiment it once per variant with a label, overrides and the same \
seeds, then wait_for_runs and compare_runs (it reports the mean and spread across seeds)."""

# How known clients are named in the IDE's approval dialogs ("Claude Code wants to edit ...").
CLIENT_NAMES = {
    "claude-code": "Claude Code",
    "claude-ai": "Claude",
    "codex-mcp-client": "Codex",
    "cursor-vscode": "Cursor",
    "gemini-cli-mcp-client": "Gemini CLI",
    "Visual Studio Code": "VS Code",
    "thetaide-tui": "ThetaIDE TUI",
}
UNKNOWN_CLIENT = "An external agent"

ListTools = Callable[[], list[dict[str, Any]]]
# (name, arguments, who) -> {"text": str, "is_error": bool, "images": [[path, caption], ...]}
CallTool = Callable[[str, dict[str, Any], str], dict[str, Any]]

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603


def client_label(info: Any) -> str:
    """The name to show the user for a client's `clientInfo`."""
    if not isinstance(info, dict):
        return UNKNOWN_CLIENT
    name = str(info.get("name") or "")
    title = str(info.get("title") or "")
    if name.startswith("pi-mcp-"):  # pi's MCP adapter names itself after the server: pi-mcp-<server>
        return "pi"
    return CLIENT_NAMES.get(name) or title or name or UNKNOWN_CLIENT


def image_content(path: str) -> dict[str, Any] | None:
    """An MCP image block for a raster image file, or None (other formats, too large, unreadable)."""
    file = Path(path)
    mime = IMAGE_TYPES.get(file.suffix.lower())
    try:
        if mime is None or file.stat().st_size > MAX_IMAGE_BYTES:
            return None
        data = file.read_bytes()
    except OSError:
        return None
    return {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": mime}


def _clip(value: Any) -> Any:
    """An argument as the activity log keeps it: long text (a whole file being written) is cut short."""
    if isinstance(value, str) and len(value) > MAX_LOGGED_TEXT:
        return f"{value[:MAX_LOGGED_TEXT]}… ({len(value)} characters)"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value[:50]]
    return value


class ActivityLog:
    """What clients did, newest last: sessions starting and ending, tool calls starting and finishing.

    Each event has a `seq` that only grows. Readers ask for the events after the last `seq` they saw, and may
    wait for new ones. `epoch` is new for every log, so a reader can tell the server restarted."""

    def __init__(self, size: int = ACTIVITY_SIZE):
        self.epoch = uuid.uuid4().hex
        self._events: deque[dict[str, Any]] = deque(maxlen=size)
        self._seq = 0
        self._calls = 0
        self._closed = False
        self._full: OrderedDict[int, dict[str, Any]] = OrderedDict()  # call -> whole arguments and result
        self._changed = threading.Condition()

    def record(self, kind: str, **fields: Any) -> dict[str, Any]:
        with self._changed:
            self._seq += 1
            event = {"seq": self._seq, "time": time.time(), "kind": kind, **fields}
            self._events.append(event)
            self._changed.notify_all()
            return event

    def new_call(self) -> int:
        with self._changed:
            self._calls += 1
            return self._calls

    def keep(self, call: int, **fields: Any) -> None:
        """Remember a call's whole arguments (when it starts) and result (when it ends), for `call_detail`."""
        with self._changed:
            self._full.setdefault(call, {"call": call}).update(fields)
            self._full.move_to_end(call)
            while len(self._full) > CALLS_KEPT:
                self._full.popitem(last=False)

    def call_detail(self, call: int) -> dict[str, Any] | None:
        with self._changed:
            kept = self._full.get(call)
            return dict(kept) if kept is not None else None

    def since(self, seq: int, wait: float = 0.0) -> dict[str, Any]:
        """Events after `seq`, waiting up to `wait` seconds for one. `missed` is True when some were dropped."""
        deadline = time.monotonic() + max(0.0, min(wait, MAX_ACTIVITY_WAIT))
        with self._changed:
            while self._seq <= seq and not self._closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._changed.wait(left)
            events = [e for e in self._events if e["seq"] > seq]
            oldest = self._events[0]["seq"] if self._events else self._seq + 1
            return {
                "epoch": self.epoch,
                "events": events,
                "next": self._seq,
                "missed": seq + 1 < oldest and self._seq > seq,
            }

    def close(self) -> None:
        """Wake every waiting reader: the server is stopping."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()


def plain(text: str) -> str:
    """HTML from describe_request as plain text, for terminals."""
    import html

    return html.unescape(re.sub(r"<[^>]+>", "", text))


class ApprovalBroker:
    """Changes waiting for the user's decision, made by a program holding the approver token (ThetaIDE's TUI).

    `request` blocks the calling (request) thread until the change is approved, rejected or times out; nobody
    deciding means no. Readers long-poll `pending(version, wait)`, whose `version` changes with the list."""

    def __init__(self, activity: ActivityLog | None = None, timeout: float = APPROVAL_TIMEOUT,
                 on_unwatched: Callable[[dict[str, Any]], None] | None = None):
        self.activity = activity
        self.timeout = timeout
        # Called with a new request when no approver is reading (no TUI open), so the user can be told elsewhere.
        self.on_unwatched = on_unwatched
        self._readers = 0
        self._last_read = float("-inf")
        self._pending: dict[str, dict[str, Any]] = {}
        self._decisions: dict[str, bool] = {}
        self._version = 0
        self._closed = False
        self._changed = threading.Condition()

    def request(self, *, client: str, tool: str, title: str, summary: str, preview: str = "",
                is_diff: bool = False, arguments: dict[str, Any] | None = None) -> bool:
        approval = uuid.uuid4().hex[:12]
        entry = {
            "id": approval,
            "time": time.time(),
            "client": client,
            "tool": tool,
            "title": title,
            "summary": plain(summary),
            "preview": preview[:MAX_PREVIEW],
            "is_diff": is_diff,
            "arguments": _clip(arguments or {}),
        }
        deadline = time.monotonic() + self.timeout
        with self._changed:
            if self._closed:
                return False
            self._pending[approval] = entry
            self._version += 1
            self._changed.notify_all()
            watched = self.watched()
        if not watched and self.on_unwatched is not None:
            with contextlib.suppress(Exception):  # a failed notification must not lose the request
                self.on_unwatched(dict(entry))
        if self.activity is not None:
            self.activity.record("approval_requested", approval=approval, client=client, tool=tool, title=title)
        with self._changed:
            while approval not in self._decisions and not self._closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._changed.wait(left)
            approved = self._decisions.pop(approval, False)
            outcome = "approved" if approved else ("rejected" if not self._closed and time.monotonic() < deadline else "expired")
            if self._pending.pop(approval, None) is not None:
                self._version += 1
                self._changed.notify_all()
        if self.activity is not None:
            self.activity.record("approval_decided", approval=approval, client=client, tool=tool, outcome=outcome)
        return approved

    def decide(self, approval: str, approve: bool) -> bool:
        """Decide a pending request. False when there is no such request (decided already, or expired)."""
        with self._changed:
            if approval not in self._pending or approval in self._decisions:
                return False
            self._decisions[approval] = bool(approve)
            self._changed.notify_all()
            return True

    def pending(self, version: int = -1, wait: float = 0.0) -> dict[str, Any]:
        """The pending requests, oldest first, once the list differs from `version` (or `wait` runs out)."""
        deadline = time.monotonic() + max(0.0, min(wait, MAX_ACTIVITY_WAIT))
        with self._changed:
            self._readers += 1
            try:
                while self._version == version and not self._closed:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._changed.wait(left)
            finally:
                self._readers -= 1
                self._last_read = time.monotonic()
            items = sorted(self._pending.values(), key=lambda e: e["time"])
            return {"version": self._version, "pending": [dict(e) for e in items]}

    def watched(self) -> bool:
        """An approver is reading now, or read within APPROVER_GRACE seconds (between two long polls)."""
        with self._changed:
            return self._readers > 0 or time.monotonic() - self._last_read < APPROVER_GRACE

    def close(self) -> None:
        """Reject everything still waiting: the server is stopping."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()


class MCPHandler:
    """JSON-RPC over MCP, without the transport: one message in, one reply (or None for a notification) out."""

    def __init__(
        self,
        list_tools: ListTools,
        call_tool: CallTool,
        instructions: str = INSTRUCTIONS,
        activity: ActivityLog | None = None,
    ):
        self._list_tools = list_tools
        self._call_tool = call_tool
        self._instructions = instructions
        self.activity = activity if activity is not None else ActivityLog()
        self._sessions: dict[str, str] = {}  # Mcp-Session-Id -> the client's name
        self._lock = threading.Lock()

    def new_session(self, client: str) -> str:
        session = uuid.uuid4().hex
        with self._lock:
            self._sessions[session] = client
        self.activity.record("session_started", client=client)
        return session

    def client(self, session: str | None) -> str | None:
        """The client's name for a session id; None for an id this server never issued."""
        if not session:
            return UNKNOWN_CLIENT
        with self._lock:
            return self._sessions.get(session)

    def end_session(self, session: str) -> bool:
        with self._lock:
            client = self._sessions.pop(session, None)
        if client is not None:
            self.activity.record("session_ended", client=client)
        return client is not None

    def handle(self, message: Any, client: str = UNKNOWN_CLIENT) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Expected a JSON-RPC 2.0 message.")
        if "method" not in message:
            return None  # a response to something we never asked: nothing to say
        request_id = message.get("id")
        is_notification = "id" not in message
        method = message.get("method")
        params = message.get("params") or {}
        try:
            if method == "initialize":
                result: Any = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [self._tool(t) for t in self._list_tools()]}
            elif method == "tools/call":
                result = self._call(params, client)
            elif is_notification:
                return None  # notifications/initialized, cancelled, ...: nothing to do
            else:
                return _error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}")
        except _InvalidParams as exc:
            return _error(request_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # a bug here must not take the server down
            return _error(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        asked = params.get("protocolVersion")
        return {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": self._instructions,
        }

    @staticmethod
    def _tool(definition: dict[str, Any]) -> dict[str, Any]:
        mutating = bool(definition.get("mutating"))
        return {
            "name": definition["name"],
            "description": definition.get("description", ""),
            "inputSchema": definition.get("input_schema") or {"type": "object", "properties": {}},
            "annotations": {
                "readOnlyHint": not mutating,
                "destructiveHint": mutating,
                "openWorldHint": False,
            },
        }

    def _call(self, params: dict[str, Any], client: str) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        arguments = {} if arguments is None else arguments  # absent is fine; [] or "x" is not
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise _InvalidParams("tools/call needs a tool name and an arguments object.")
        definitions = {t["name"]: t for t in self._list_tools()}
        if name not in definitions:
            raise _InvalidParams(f"Unknown tool: {name}")
        call = self.activity.new_call()
        mutating = bool(definitions[name].get("mutating"))
        self.activity.record(
            "call_started", call=call, client=client, tool=name, arguments=_clip(arguments), mutating=mutating
        )
        self.activity.keep(call, client=client, tool=name, arguments=arguments)
        started = time.monotonic()
        outcome: dict[str, Any] = {"text": "The call failed inside ThetaIDE.", "is_error": True}
        try:
            outcome = self._call_tool(name, arguments, client)
        finally:
            self.activity.record(
                "call_finished",
                call=call,
                client=client,
                tool=name,
                is_error=bool(outcome.get("is_error")),
                duration_ms=round((time.monotonic() - started) * 1000),
                preview=_clip(str(outcome.get("text", ""))),
                images=len(outcome.get("images") or ()),
            )
            text = str(outcome.get("text", ""))
            self.activity.keep(
                call,
                is_error=bool(outcome.get("is_error")),
                result=text[:MAX_KEPT_TEXT],
                result_chars=len(text),
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": str(outcome.get("text", ""))}]
        for path, caption in outcome.get("images") or ():
            block = image_content(path)
            if block is not None:
                content.append(block)
            else:
                content.append({"type": "text", "text": f"Image not attached ({caption or 'figure'}): {path}"})
        return {"content": content, "isError": bool(outcome.get("is_error"))}


class _InvalidParams(Exception):
    pass


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that hung up mid-wait (a dashboard quitting during a long poll) is not an error."""
        import sys

        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


class MCPServer:
    """The HTTP side: listens on 127.0.0.1 and hands each authorised message to an MCPHandler."""

    def __init__(
        self,
        list_tools: ListTools,
        call_tool: CallTool,
        *,
        token: str | None = None,
        port: int = 0,
        instructions: str = INSTRUCTIONS,
        approvals: ApprovalBroker | None = None,
        approver_token: str | None = None,
        on_shutdown: Callable[[], None] | None = None,
    ):
        self.token = token or secrets.token_urlsafe(32)
        # Called (on a server thread, after the reply) when the approver asks the process to stop.
        self.on_shutdown = on_shutdown
        self.activity = ActivityLog()
        self.handler = MCPHandler(list_tools, call_tool, instructions, self.activity)
        # Window-less servers take decisions over HTTP; with a window, the IDE's dialog asks instead.
        self.approvals = approvals
        if approvals is not None:
            approvals.activity = approvals.activity or self.activity
            self.approver_token = approver_token or secrets.token_urlsafe(32)
        else:
            self.approver_token = None
        self._requested_port = port
        self._http: ThreadingHTTPServer | None = None

    @property
    def running(self) -> bool:
        return self._http is not None

    @property
    def port(self) -> int:
        if self._http is None:
            raise RuntimeError("The MCP server is not running.")
        return self._http.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{ENDPOINT}"

    def start(self) -> None:
        if self._http is not None:
            return
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                if urlparse(self.path).path == APPROVALS_ENDPOINT:
                    server._decide(self)
                elif urlparse(self.path).path == SHUTDOWN_ENDPOINT:
                    server._shutdown(self)
                else:
                    server._post(self)

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == ACTIVITY_ENDPOINT:
                    server._activity(self)
                elif path == CALL_ENDPOINT:
                    server._call_detail(self)
                elif path == APPROVALS_ENDPOINT:
                    server._list_approvals(self)
                elif server._checked(self):
                    server._reply(self, 405, None, {"Allow": "POST, DELETE"})

            def do_DELETE(self) -> None:
                if server._checked(self):
                    ended = server.handler.end_session(self.headers.get("Mcp-Session-Id", ""))
                    server._reply(self, 200 if ended else 404, None)

            def log_message(self, *_args: Any) -> None:  # keep the IDE's console quiet
                pass

        self._http = _HTTPServer(("127.0.0.1", self._requested_port), Handler)
        threading.Thread(target=self._http.serve_forever, name="theta-mcp", daemon=True).start()

    def stop(self) -> None:
        if self._http is not None:
            self.activity.close()  # release readers waiting for news, or shutdown waits for them
            if self.approvals is not None:
                self.approvals.close()
            self._http.shutdown()
            self._http.server_close()
            self._http = None

    # ── Requests ──────────────────────────────────────────────────────────

    def _checked(self, request: BaseHTTPRequestHandler, path: str = ENDPOINT, token: str | None = None) -> bool:
        """Path, Host, Origin and token; replies with the error and returns False when one is wrong."""
        expected = self.token if token is None else token
        if urlparse(request.path).path != path:
            self._reply(request, 404, None)
            return False
        loopback = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        if request.headers.get("Host", "") not in loopback:
            self._reply(request, 403, None)  # DNS rebinding: a page on another name reached this port
            return False
        origin = request.headers.get("Origin")
        if origin is not None and urlparse(origin).netloc not in loopback:
            self._reply(request, 403, None)  # a web page in a browser
            return False
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(
            token.strip().encode("utf-8"), expected.encode("utf-8")
        ):
            self._reply(request, 401, None, {"WWW-Authenticate": 'Bearer realm="ThetaIDE"'})
            return False
        return True

    def _activity(self, request: BaseHTTPRequestHandler) -> None:
        """GET /mcp/activity?since=<seq>&wait=<seconds>: the activity log after `since`."""
        if not self._checked(request, ACTIVITY_ENDPOINT):
            return
        query = parse_qs(urlparse(request.path).query)
        try:
            since = int(query.get("since", ["0"])[0])
            wait = float(query.get("wait", ["0"])[0])
        except ValueError:
            self._reply(request, 400, None)
            return
        self._reply(request, 200, self.activity.since(since, wait))

    def _call_detail(self, request: BaseHTTPRequestHandler) -> None:
        """GET /mcp/activity/call?call=<n>: a recent call's whole arguments and result (404 once forgotten)."""
        if not self._checked(request, CALL_ENDPOINT):
            return
        try:
            call = int(parse_qs(urlparse(request.path).query).get("call", [""])[0])
        except ValueError:
            self._reply(request, 400, None)
            return
        detail = self.activity.call_detail(call)
        self._reply(request, 200 if detail is not None else 404, detail)

    def _approver(self, request: BaseHTTPRequestHandler) -> bool:
        """Checks for the approval endpoints: they exist only without a window, and take the approver token."""
        if self.approvals is None or self.approver_token is None:
            self._reply(request, 404, None)
            return False
        return self._checked(request, APPROVALS_ENDPOINT, self.approver_token)

    def _list_approvals(self, request: BaseHTTPRequestHandler) -> None:
        """GET /mcp/approvals?version=<v>&wait=<seconds>: the pending requests, once they differ from <v>."""
        if not self._approver(request):
            return
        query = parse_qs(urlparse(request.path).query)
        try:
            version = int(query.get("version", ["-1"])[0])
            wait = float(query.get("wait", ["0"])[0])
        except ValueError:
            self._reply(request, 400, None)
            return
        self._reply(request, 200, self.approvals.pending(version, wait))

    def _shutdown(self, request: BaseHTTPRequestHandler) -> None:
        """POST /mcp/shutdown: stop the daemon. Only whoever decides approvals may, and only without a window."""
        if self.on_shutdown is None or self.approver_token is None:
            self._reply(request, 404, None)
            return
        if not self._checked(request, SHUTDOWN_ENDPOINT, self.approver_token):
            return
        self._reply(request, 202, {"stopping": True})
        self.on_shutdown()

    def _decide(self, request: BaseHTTPRequestHandler) -> None:
        """POST /mcp/approvals {"id": ..., "approve": true|false}."""
        if not self._approver(request):
            return
        body = self._body(request)
        if isinstance(body, int):
            self._reply(request, body, None)
            return
        try:
            message = json.loads(body.decode("utf-8"))
            approval, approve = str(message["id"]), message["approve"]
            if not isinstance(approve, bool):
                raise ValueError
        except (UnicodeDecodeError, ValueError, KeyError, TypeError):
            self._reply(request, 400, {"error": 'Expected {"id": "...", "approve": true or false}.'})
            return
        decided = self.approvals.decide(approval, approve)
        self._reply(request, 200 if decided else 404, {"decided": decided})

    @staticmethod
    def _body(request: BaseHTTPRequestHandler) -> bytes | int:
        """The request body, from Content-Length or chunked transfer encoding (which Claude Code uses).
        An HTTP status instead when it is missing, malformed or too large."""
        if "chunked" in request.headers.get("Transfer-Encoding", "").lower():
            data = bytearray()
            while True:
                size_line = request.rfile.readline(1024)
                try:
                    size = int(size_line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    return 400
                if size == 0:
                    while request.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                        pass  # trailers
                    return bytes(data) if data else 400
                if len(data) + size > MAX_BODY:
                    return 413
                data += request.rfile.read(size)
                request.rfile.readline(1024)  # the CRLF after each chunk
        try:
            length = int(request.headers.get("Content-Length") or 0)
        except ValueError:
            return 400
        if length > MAX_BODY:
            return 413
        return request.rfile.read(length) if length > 0 else 400

    def _post(self, request: BaseHTTPRequestHandler) -> None:
        if not self._checked(request):
            return
        body = self._body(request)
        if isinstance(body, int):
            self._reply(request, body, None)
            return
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._reply(request, 400, _error(None, PARSE_ERROR, "The body is not valid JSON."))
            return
        if isinstance(message, list):  # batches were dropped from MCP in 2025-06-18
            self._reply(request, 400, _error(None, INVALID_REQUEST, "Send one JSON-RPC message per request."))
            return

        headers: dict[str, str] = {}
        if isinstance(message, dict) and message.get("method") == "initialize":
            client = client_label((message.get("params") or {}).get("clientInfo"))
            headers["Mcp-Session-Id"] = self.handler.new_session(client)
        else:
            client = self.handler.client(request.headers.get("Mcp-Session-Id"))
            if client is None:  # an id from before a restart: the client must initialize again
                self._reply(request, 404, _error(None, INVALID_REQUEST, "Unknown session; initialize again."))
                return
        reply = self.handler.handle(message, client)
        if reply is None:
            self._reply(request, 202, None, headers)
        else:
            self._reply(request, 200, reply, headers)

    @staticmethod
    def _reply(
        request: BaseHTTPRequestHandler, status: int, body: dict[str, Any] | None, headers: dict[str, str] | None = None
    ) -> None:
        data = json.dumps(body).encode("utf-8") if body is not None else b""
        request.send_response(status)
        for key, value in (headers or {}).items():
            request.send_header(key, value)
        if body is not None:
            request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        # One request per connection: a refused request's unread body can never be taken for the next one.
        request.send_header("Connection", "close")
        request.close_connection = True
        request.end_headers()
        if data:
            request.wfile.write(data)
