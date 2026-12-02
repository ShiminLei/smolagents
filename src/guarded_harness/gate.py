"""Pre-execution rules for Harness tool calls."""

import json
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from uuid import uuid4

from smolagents.memory import ToolCall
from smolagents.tools import Tool, validate_tool_arguments

from .sandbox import Sandbox, SandboxError


class GateError(ValueError):
    def __init__(self, call_id: str | None, code: str, message: str):
        super().__init__(message)
        self.call_id = call_id
        self.code = code

    def as_dict(self) -> dict:
        return {"status": "DENIED", "tool_call_id": self.call_id, "code": self.code, "message": str(self)}


@dataclass(frozen=True)
class PendingApproval:
    id: str
    call_id: str
    tool: str
    arguments_json: str
    target_version: str | None

    def as_dict(self) -> dict:
        return {
            "status": "WAITING_APPROVAL",
            "approval_id": self.id,
            "tool_call_id": self.call_id,
            "tool": self.tool,
            "arguments": json.loads(self.arguments_json),
        }


class ApprovalRequired(Exception):
    def __init__(self, request: PendingApproval):
        super().__init__("The write requires approval.")
        self.request = request


class Gate:
    def __init__(self, tools: Mapping[str, Tool], allowed_tools: Collection[str], sandbox: Sandbox | None):
        self._tools = tools
        self._allowed_tools = frozenset(allowed_tools)
        self._sandbox = sandbox
        self._pending: PendingApproval | None = None
        self._used_approvals: dict[str, str] = {}
        self._write_calls: set[str] = set()
        self._last_action: tuple[str, str] | None = None
        self._consecutive = 0

    @property
    def pending(self) -> PendingApproval | None:
        return self._pending

    def start_run(self) -> None:
        self._pending = None
        self._used_approvals.clear()
        self._last_action = None
        self._consecutive = 0
        self._write_calls.clear()

    def snapshot(self) -> dict:
        return {
            "pending": asdict(self._pending) if self._pending is not None else None,
            "used_approvals": self._used_approvals.copy(),
            "write_calls": sorted(self._write_calls),
            "last_action": self._last_action,
            "consecutive": self._consecutive,
        }

    def restore(self, snapshot: dict) -> None:
        pending = snapshot["pending"]
        self._pending = PendingApproval(**pending) if pending is not None else None
        self._used_approvals = snapshot["used_approvals"].copy()
        self._write_calls = set(snapshot["write_calls"])
        action = snapshot["last_action"]
        self._last_action = tuple(action) if action is not None else None
        self._consecutive = snapshot["consecutive"]

    def invalidate_approval(self) -> None:
        self._pending = None

    def authorize(self, call: ToolCall, *, approval: PendingApproval | None = None) -> None:
        try:
            tool = self._tools.get(call.name)
            if tool is None or call.name not in self._allowed_tools:
                raise GateError(call.id, "TOOL_NOT_ALLOWED", "The tool is not allowed.")
            arguments = {} if call.arguments is None else call.arguments
            if not isinstance(arguments, dict):
                raise TypeError("Tool arguments must be an object.")
            validate_tool_arguments(tool, arguments)
            serialized = json.dumps(arguments, sort_keys=True, allow_nan=False)
            version = self._check_boundary(call.name, arguments)
        except (ValueError, TypeError) as error:
            if approval is None:
                self._last_action = None
                self._consecutive = 0
            if isinstance(error, GateError):
                raise
            code = "SANDBOX_DENIED" if isinstance(error, SandboxError) else "INVALID_ARGUMENTS"
            raise GateError(call.id, code, str(error)) from error

        if self._sandbox is not None and call.name == "write_file" and call.id in self._write_calls:
            raise GateError(call.id, "APPROVAL_USED", "This write call has already been executed.")

        if approval is None:
            # 工具名和规范化参数相同才算连续重复，模型换一个调用 ID 也不会重置次数。
            action = (call.name, serialized)
            self._consecutive = self._consecutive + 1 if action == self._last_action else 1
            self._last_action = action
            if self._consecutive >= 3:
                raise GateError(call.id, "REPEATED_ACTION", "This action was requested three times in a row.")

        if self._sandbox is None or call.name != "write_file":
            return
        if approval is None:
            self._pending = PendingApproval(uuid4().hex, call.id, call.name, serialized, version)
            raise ApprovalRequired(self._pending)
        if (approval.call_id, approval.tool, approval.arguments_json) != (call.id, call.name, serialized):
            raise GateError(call.id, "APPROVAL_MISMATCH", "The approval does not match this write.")
        if approval.target_version != version:
            raise GateError(call.id, "STALE_APPROVAL", "The write target changed while awaiting approval.")
        # 在进入工具函数前占用这条写入，失败后也不会自动重试同一个审批。
        self._write_calls.add(call.id)

    def take_approval(self, approval_id: str) -> PendingApproval:
        if approval_id in self._used_approvals:
            raise GateError(self._used_approvals[approval_id], "APPROVAL_USED", "This approval was already used.")
        if self._pending is None or self._pending.id != approval_id:
            raise GateError(None, "UNKNOWN_APPROVAL", "No pending write matches this approval.")
        approval = self._pending
        self._pending = None
        self._used_approvals[approval_id] = approval.call_id
        return approval

    def _check_boundary(self, name: str, arguments: dict) -> str | None:
        if self._sandbox is not None:
            if name == "read_file":
                self._sandbox.check_read(arguments["path"])
            elif name == "write_file":
                return self._sandbox.write_version(arguments["path"], arguments["content"])
            elif name == "run_test":
                self._sandbox.check_command(arguments["command"])
        return None
