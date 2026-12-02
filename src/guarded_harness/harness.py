"""Connect ToolCallingAgent's model loop to the Harness tool dispatcher."""

from collections.abc import Callable, Generator
from typing import Any

from smolagents.agents import ToolCallingAgent, ToolOutput
from smolagents.memory import ActionStep, ToolCall
from smolagents.models import ChatMessage, Model
from smolagents.tools import Tool
from smolagents.utils import AgentExecutionError, AgentToolCallError


class _HarnessAgent(ToolCallingAgent):
    def __init__(self, tools: list[Tool], model: Model, dispatch: Callable[[ToolCall], ToolOutput]):
        # 继承模型调用和对话循环，把工具分发交给 Harness 提供的回调。
        super().__init__(tools=tools, model=model)
        self._dispatch = dispatch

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

    def __init__(self, tools: list[Tool], model: Model):
        self._agent = _HarnessAgent(tools, model, self._dispatch)

    def run(self, task: str) -> Any:
        """Run a task using the underlying Agent's model and memory loop."""
        return self._agent.run(task)

    def _dispatch(self, call: ToolCall) -> ToolOutput:
        # 工具执行统一经过这里。后续 Gate 的校验和审批会放在调用工具之前。
        try:
            result = self._agent.execute_tool_call(call.name, call.arguments or {})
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
