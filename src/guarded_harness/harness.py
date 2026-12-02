"""Connect ToolCallingAgent's model loop to the Harness tool dispatcher."""

import json
from collections.abc import Callable, Collection, Generator
from threading import Event, Lock
from typing import Any

from smolagents.agents import ToolCallingAgent, ToolOutput
from smolagents.memory import ActionStep, ToolCall
from smolagents.models import ChatMessage, Model
from smolagents.tools import Tool
from smolagents.utils import AgentExecutionError, AgentToolCallError

from .gate import ApprovalRequired, Gate, GateError, PendingApproval
from .sandbox import Sandbox


class _HarnessAgent(ToolCallingAgent):
    def __init__(self, tools: list[Tool], model: Model, dispatch: Callable[[ToolCall], ToolOutput]):
        # 继承模型调用和对话循环，把工具分发交给 Harness 提供的回调。
        super().__init__(tools=tools, model=model)
        self._dispatch = dispatch

    def _substitute_state_variables(self, arguments: dict[str, str] | str) -> dict[str, Any] | str:
        # Gate 校验的是实际执行的参数，执行前不再将字符串替换为内存变量。
        return arguments

    def process_tool_calls(
        self, chat_message: ChatMessage, memory_step: ActionStep
    ) -> Generator[ToolCall | ToolOutput]:
        # 将模型响应转成框架内部的 ToolCall，保留原始 ID 和顺序。
        calls = [
            ToolCall(name=call.function.name, arguments=call.function.arguments, id=call.id)
            for call in chat_message.tool_calls or []
        ]
        # 执行前检查整批调用。重复 ID 会让结果难以对应，final_answer 必须单独调用。
        if len({call.id for call in calls}) != len(calls):
            raise AgentToolCallError("Tool calls in the same response must have unique IDs.", self.logger)
        if len(calls) > 1 and any(call.name == "final_answer" for call in calls):
            raise AgentToolCallError("Call final_answer on its own.", self.logger)

        memory_step.tool_calls = []
        for call in calls:
            memory_step.tool_calls.append(call)
            # 先向框架报告调用，再执行。当前调用处理完才会轮到下一个。
            yield call
            output = self._dispatch(call)
            # 框架会把 observations 转成下一轮的工具反馈。带上 ID 方便模型对应结果。
            observation = f"Call id: {call.id}\n{output.observation}"
            if memory_step.observations:
                observation = f"{memory_step.observations}\n{observation}"
            memory_step.observations = observation
            yield output


class Harness:
    """Run repository tools through a single, serial dispatch point."""

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        *,
        sandbox: Sandbox | None = None,
        allowed_tools: Collection[str] | None = None,
    ):
        # 普通工具由调用方提供。文件读写和测试命令统一由 Sandbox 提供。
        if Sandbox.TOOL_NAMES.intersection(tool.name for tool in tools):
            raise ValueError("Register repository file and test tools by providing a Sandbox.")
        self._cancel = Event()
        self._lock = Lock()
        sandbox_tools = sandbox.tools(cancel=self._cancel) if sandbox is not None else []
        self._agent = _HarnessAgent([*tools, *sandbox_tools], model, self._dispatch)
        allowed = self._agent.tools.keys() if allowed_tools is None else {*allowed_tools, "final_answer"}
        self._gate = Gate(self._agent.tools, allowed, sandbox)

    def run(self, task: str) -> Any:
        """Run a task using the underlying Agent's model and memory loop."""
        with self._lock:
            if self._gate.pending is not None:
                return self._gate.pending.as_dict()
            self._cancel.clear()
            self._gate.start_run()
            try:
                return self._agent.run(task)
            except ApprovalRequired as pause:
                # 退出 Agent 循环，审批前既不执行写入，也不执行本轮剩余工具。
                return pause.request.as_dict()

    def approve(self, approval_id: str) -> Any:
        """Approve and execute the pending write once in this process."""
        with self._lock:
            try:
                approval = self._gate.take_approval(approval_id)
            except GateError as error:
                return error.as_dict()
            call = ToolCall(approval.tool, json.loads(approval.arguments_json), approval.call_id)
            return self._dispatch(call, approval=approval).output

    def cancel(self) -> None:
        """Signal cancellation to the current test process."""
        self._cancel.set()

    def _dispatch(self, call: ToolCall, *, approval: PendingApproval | None = None) -> ToolOutput:
        # 所有工具先过 Gate。拒绝结果带回原始调用 ID，工具函数不会执行。
        try:
            self._gate.authorize(call, approval=approval)
            result = self._agent.execute_tool_call(call.name, call.arguments or {})
        except GateError as error:
            failure = error.as_dict()
            return ToolOutput(call.id, failure, False, f"Error: {json.dumps(failure, ensure_ascii=False)}", call)
        except AgentExecutionError as error:
            # 将失败作为这条调用的结果返回。即使 final_answer 失败，也不会结束任务。
            return ToolOutput(call.id, error.dict(), False, f"Error: {error}", call)
        return ToolOutput(
            id=call.id,
            output=result,
            is_final_answer=call.name == "final_answer",
            observation=str(result).strip(),
            tool_call=call,
        )
