"""Connect ToolCallingAgent's model loop to the Harness tool dispatcher."""

import json
import time
from collections.abc import Callable, Collection, Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from smolagents.agents import ToolCallingAgent, ToolOutput
from smolagents.memory import ActionStep, TaskStep, ToolCall
from smolagents.models import ChatMessage, Model
from smolagents.monitoring import Timing
from smolagents.tools import Tool
from smolagents.utils import AgentError, AgentExecutionError, AgentGenerationError, AgentToolCallError

from .audit import AuditLog
from .completion import CompletionSpec, TaskKind, text_version
from .gate import ApprovalRequired, Gate, GateError, PendingApproval
from .sandbox import Sandbox, SandboxError
from .state_store import RunState, StateStore, StepState, StopReason


class _RunCancelled(Exception):
    pass


class _BudgetStop(Exception):
    def __init__(self, reason: StopReason):
        super().__init__(reason.value)
        self.reason = reason


class _HarnessAgent(ToolCallingAgent):
    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        dispatch: Callable[[ToolCall], ToolOutput],
        prepare: Callable[[list[ToolCall], ActionStep], None],
    ):
        # 继承模型调用和对话循环，把工具分发交给 Harness 提供的回调。
        super().__init__(tools=tools, model=model)
        self._dispatch = dispatch
        self._prepare = prepare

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

        self._prepare(calls, memory_step)
        yield from self.dispatch_calls(calls, memory_step)

    def dispatch_calls(self, calls: list[ToolCall], memory_step: ActionStep) -> Generator[ToolCall | ToolOutput]:
        if memory_step.tool_calls is None:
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
    """Run repository tools with pre-execution checks and resumable state."""

    def __init__(
        self,
        tools: list[Tool],
        model: Model,
        *,
        sandbox: Sandbox | None = None,
        allowed_tools: Collection[str] | None = None,
        state_dir: Path | None = None,
        max_steps: int = 20,
        max_tokens: int | None = None,
    ):
        # 普通工具由调用方提供。文件读写和测试命令统一由 Sandbox 提供。
        if Sandbox.TOOL_NAMES.intersection(tool.name for tool in tools):
            raise ValueError("Register repository file and test tools by providing a Sandbox.")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        state_dir = Path(state_dir).resolve() if state_dir is not None else None
        if state_dir is not None and sandbox is not None and state_dir.is_relative_to(sandbox.root):
            raise ValueError("Keep checkpoints and audit logs outside the tool-accessible workspace.")
        self._cancel = Event()
        self._lock = Lock()
        self._sandbox = sandbox
        self._store = StateStore(state_dir) if state_dir is not None else None
        self._max_steps = max_steps
        self._max_tokens = max_tokens
        self._state: RunState | None = None
        sandbox_tools = sandbox.tools(cancel=self._cancel) if sandbox is not None else []
        self._agent = _HarnessAgent([*tools, *sandbox_tools], model, self._dispatch, self._prepare)
        allowed = self._agent.tools.keys() if allowed_tools is None else {*allowed_tools, "final_answer"}
        self._gate = Gate(self._agent.tools, allowed, sandbox)

    @property
    def run_id(self) -> str | None:
        return self._state.id if self._state is not None else None

    def run(self, task: str, *, plan: list[str] | None = None, completion: CompletionSpec | None = None) -> Any:
        """Start a run, or return the approval currently blocking this Harness."""
        with self._lock:
            if self._state is not None and self._state.status == "WAITING_APPROVAL":
                with self._session(self._state.id) as state:
                    return self._result(state)
            snapshot = None
            if completion is not None:
                if self._sandbox is None:
                    raise ValueError("Repository completion checks require a Sandbox.")
                completion = completion.configured(self._sandbox)
                snapshot = self._sandbox.workspace_snapshot()
            version = snapshot.version if snapshot is not None else None
            if snapshot is None and self._sandbox is not None and self._store is not None:
                version = self._sandbox.workspace_version()
            run_id = uuid4().hex
            with self._session(run_id, create=True):
                self._gate.start_run()
                self._state = RunState(
                    run_id,
                    task,
                    list(plan or []),
                    self._max_steps,
                    version,
                    max_tokens=self._max_tokens,
                    completion=completion,
                    baseline_files=snapshot.files if snapshot is not None else {},
                )
                self._save()
                self._audit("run", "STARTED")
                return self._drive()

    def resume(self, run_id: str) -> Any:
        """Restore a run and continue from its last safe boundary."""
        with self._lock, self._session(run_id) as state:
            if self._check_recovery(state):
                self._audit("checkpoint", "RESTORED")
                if state.status in {"RUNNING", "INTERRUPTED"}:
                    return self._drive()
            return self._result(state)

    def approve(self, approval_id: str, *, run_id: str | None = None, actor: str = "user") -> Any:
        """Record approval and execute the original pending write once."""
        with self._lock:
            run_id = run_id or self.run_id
            if run_id is None:
                return GateError(None, "UNKNOWN_APPROVAL", "No pending write matches this approval.").as_dict()
            with self._session(run_id) as state:
                if not self._check_recovery(state):
                    return self._result(state)
                try:
                    approval = self._gate.take_approval(approval_id)
                except GateError as error:
                    self._audit(error.code, "DENIED", actor=actor, call_id=error.call_id)
                    return error.as_dict()
                call = ToolCall(approval.tool, json.loads(approval.arguments_json), approval.call_id)
                state.status = "RUNNING"
                self._audit("approval", "APPROVED", actor=actor, call=call)
                try:
                    return self._dispatch(call, approval=approval).output
                except KeyboardInterrupt:
                    return self._interrupted()

    def cancel(self) -> None:
        """Signal cancellation to a running test process."""
        self._cancel.set()

    @contextmanager
    def _session(self, run_id: str, *, create: bool = False) -> Iterator[RunState | None]:
        lease = self._store.lease(run_id, create=create) if self._store is not None else nullcontext()
        with lease:
            if not create:
                if self._store is not None:
                    self._state = self._store.load(run_id)
                if self._state is None or self._state.id != run_id:
                    raise ValueError("The run is not available.")
                self._gate.restore(self._state.gate)
            yield self._state

    def _save(self) -> None:
        self._state.gate = self._gate.snapshot()
        if self._store is not None:
            self._store.save(self._state)

    def _audit(
        self,
        rule: str,
        decision: str,
        *,
        actor: str = "harness",
        call: ToolCall | None = None,
        call_id: str | None = None,
        step: int | None = None,
    ) -> None:
        if self._store is not None:
            state = self._state
            AuditLog(self._store.run_dir(state.id) / "audit.jsonl", state.id).record(
                rule,
                decision,
                actor=actor,
                step=step if step is not None else (state.current.number if state.current is not None else None),
                tool_call_id=call.id if call is not None else call_id,
                tool=call.name if call is not None else None,
            )

    def _workspace_version(self) -> str | None:
        checked_run = self._state is not None and self._state.completion is not None
        if self._sandbox is not None and (self._store is not None or checked_run):
            return self._sandbox.workspace_version()
        return None

    def _check_recovery(self, state: RunState) -> bool:
        if state.in_flight is not None:
            if state.status != "UNKNOWN_RESULT":
                self._stop(StopReason.UNKNOWN_RESULT, call_id=state.in_flight)
            return False
        if state.status in {"COMPLETED", "STOPPED", "WORKSPACE_CHANGED", "UNKNOWN_RESULT"}:
            return state.status != "WORKSPACE_CHANGED" and state.status != "UNKNOWN_RESULT"
        try:
            unchanged = state.workspace_version == self._workspace_version()
        except (OSError, SandboxError):
            unchanged = False
        if not unchanged:
            pending = self._gate.pending
            self._gate.invalidate_approval()
            for item in state.evidence:
                item["valid"] = False
            self._stop(StopReason.WORKSPACE_CHANGED, call_id=pending.call_id if pending is not None else None)
            return False
        return True

    def _stop(self, reason: StopReason, *, call_id: str | None = None, status: str | None = None) -> dict:
        self._state.status = status or reason.value
        self._state.stop_reason = reason.value
        self._save()
        self._audit("state", reason.value, call_id=call_id)
        return self._result(self._state)

    def _result(self, state: RunState) -> Any:
        if state.status == "WAITING_APPROVAL":
            return {**self._gate.pending.as_dict(), "run_id": state.id}
        if state.status == "COMPLETED":
            return state.steps[-1].answer
        return {"run_id": state.id, "status": state.status, "stop_reason": state.stop_reason}

    def _interrupted(self) -> dict:
        if self._state.in_flight is not None:
            return self._stop(StopReason.UNKNOWN_RESULT, call_id=self._state.in_flight)
        return self._stop(StopReason.INTERRUPTED)

    def _prepare(self, calls: list[ToolCall], step: ActionStep) -> None:
        model_output = step.model_output if isinstance(step.model_output, str) else None
        tokens = step.token_usage.total_tokens if step.token_usage is not None else None
        saved_calls = []
        for call in calls:
            saved = asdict(call)
            try:
                json.dumps(saved["arguments"], allow_nan=False)
            except (TypeError, ValueError):
                # 无法保存的参数仍保留为无效调用，恢复时同样会被 Gate 拒绝。
                saved["arguments"] = "Arguments could not be encoded as JSON."
            saved_calls.append(saved)
        self._state.current = StepState(step.step_number, saved_calls, model_output, tokens=tokens)
        self._save()
        self._check_token_budget()

    def _check_token_budget(self) -> None:
        state = self._state
        if state.max_tokens is None:
            return
        usage = [step.tokens for step in state.steps]
        if state.current is not None:
            usage.append(state.current.tokens)
        if any(tokens is None for tokens in usage):
            raise _BudgetStop(StopReason.TOKEN_USAGE_UNAVAILABLE)
        if sum(tokens for tokens in usage if tokens is not None) >= state.max_tokens:
            raise _BudgetStop(StopReason.TOKEN_BUDGET)

    def _memory_step(self, step: StepState) -> ActionStep:
        now = time.time()
        return ActionStep(
            step_number=step.number,
            timing=Timing(start_time=now, end_time=now),
            model_output=step.model_output,
            tool_calls=[ToolCall(**call) for call in step.calls[: len(step.observations)]] or None,
            observations="\n".join(step.observations) or None,
            error=AgentError(step.error, self._agent.logger) if step.error is not None else None,
            is_final_answer=step.final,
        )

    def _drive(self) -> Any:
        state = self._state
        self._cancel.clear()
        state.status = "RUNNING"
        state.stop_reason = None
        plan = "\n".join(f"- {item}" for item in state.plan)
        task = f"{state.task}\n\nPlan:\n{plan}" if plan else state.task
        if state.completion is not None:
            task += f"\n\nCompletion requirements:\n{state.completion.instructions()}"
        self._agent.memory.steps = [TaskStep(task), *(self._memory_step(step) for step in state.steps)]
        try:
            while state.current is not None or len(state.steps) < state.max_steps:
                self._check_token_budget()
                if state.current is None:
                    number = len(state.steps) + 1
                    memory = ActionStep(step_number=number, timing=Timing(start_time=time.time()))
                    try:
                        for _ in self._agent._step_stream(memory):
                            pass
                    except AgentGenerationError:
                        self._stop(StopReason.INTERRUPTED)
                        raise
                    except AgentError as error:
                        self._prepare([], memory)
                        state.current.error = str(error)
                else:
                    # 已完成的调用结果已在检查点中，从剩余调用继续，无需模型重新生成本轮。
                    current = state.current
                    memory = self._memory_step(current)
                    remaining = [ToolCall(**call) for call in current.calls[len(current.observations) :]]
                    for _ in self._agent.dispatch_calls(remaining, memory):
                        pass

                step = state.current
                state.steps.append(step)
                state.current = None
                self._agent.memory.steps.append(self._memory_step(step))
                if step.final:
                    state.status = "COMPLETED"
                    self._save()
                    self._audit("run", "COMPLETED", step=step.number)
                    return step.answer
                self._save()
                self._audit("checkpoint", "STEP_SAVED", step=step.number)
                if self._cancel.is_set():
                    return self._interrupted()
        except ApprovalRequired:
            return self._result(state)
        except (KeyboardInterrupt, _RunCancelled):
            return self._interrupted()
        except _BudgetStop as stopped:
            return self._stop(stopped.reason, status="STOPPED")
        return self._stop(StopReason.MAX_STEPS, status="STOPPED")

    def _dispatch(self, call: ToolCall, *, approval: PendingApproval | None = None) -> ToolOutput:
        # 所有工具先过 Gate。拒绝结果带回原始调用 ID，工具函数不会执行。
        if approval is None and self._cancel.is_set():
            raise _RunCancelled
        state = self._state
        try:
            self._gate.authorize(call, approval=approval)
            if call.name == "final_answer" and state.completion is not None:
                self._check_completion(call)
        except ApprovalRequired:
            state.status = "WAITING_APPROVAL"
            state.stop_reason = StopReason.APPROVAL_REQUIRED.value
            self._save()
            self._audit("approval", "WAITING_APPROVAL", actor="model", call=call)
            raise
        except GateError as error:
            failure = error.as_dict()
            output = ToolOutput(call.id, failure, False, f"Error: {json.dumps(failure, ensure_ascii=False)}", call)
            self._audit(error.code, "DENIED", actor="model" if approval is None else "harness", call=call)
        else:
            self._audit("gate", "ALLOWED", actor="model", call=call)
            if call.name in Sandbox.TOOL_NAMES:
                self._audit("sandbox", "ALLOWED", call=call)
            if approval is not None:
                # 先可靠地记录已开始，再允许实际写盘。恢复遇到这个标记必须停住。
                state.in_flight = call.id
                self._save()
            self._audit("execution", "STARTED", call=call)
            test_version = None
            if (
                call.name == "run_test"
                and state.completion is not None
                and state.completion.kind is TaskKind.TEST_REPAIR
            ):
                test_version = self._test_version()
            try:
                result = self._agent.execute_tool_call(call.name, call.arguments or {})
            except AgentExecutionError as error:
                if approval is not None:
                    failure = self._stop(StopReason.UNKNOWN_RESULT, call_id=call.id)
                    return ToolOutput(call.id, failure, False, f"Error: {error}", call)
                output = ToolOutput(call.id, error.dict(), False, f"Error: {error}", call)
                self._audit("execution", "FAILED", call=call)
            else:
                output = ToolOutput(call.id, result, call.name == "final_answer", str(result).strip(), call)
                if approval is not None:
                    previous_version = state.workspace_version
                    state.workspace_version = self._workspace_version()
                    if previous_version != state.workspace_version:
                        for item in state.evidence:
                            item["valid"] = False
                if call.name in Sandbox.TOOL_NAMES:
                    self._record_evidence(call, result, test_version)
                self._audit("execution", "FINISHED", call=call)

        step = state.current
        step.observations.append(f"Call id: {call.id}\n{output.observation}")
        step.final = output.is_final_answer
        if step.final:
            step.answer = json.loads(json.dumps(output.output, default=str, allow_nan=False))
        state.in_flight = None
        state.stop_reason = None
        self._save()
        self._audit("checkpoint", "CALL_SAVED", call=call)
        return output

    def _check_completion(self, call: ToolCall) -> None:
        state = self._state
        try:
            snapshot = self._sandbox.workspace_snapshot()
        except (OSError, SandboxError) as error:
            raise GateError(call.id, "INCOMPLETE", "The current workspace could not be verified.") from error
        missing = state.completion.missing(self._sandbox, snapshot, state.baseline_files, state.evidence)
        if missing:
            raise GateError(call.id, "INCOMPLETE", " ".join(missing))
        self._audit("completion", "ALLOWED", call=call)

    def _test_version(self) -> str | None:
        try:
            return self._sandbox.workspace_version()
        except (OSError, SandboxError):
            return None

    def _record_evidence(self, call: ToolCall, result: Any, test_version: str | None) -> None:
        state = self._state
        evidence = {
            "tool_call_id": call.id,
            "tool": call.name,
            "workspace_version": state.workspace_version,
            "result": result,
            "valid": True,
        }
        if call.name == "read_file":
            evidence.update(result=call.arguments["path"], file_version=text_version(result))
        if call.name == "write_file":
            evidence["file_version"] = text_version(call.arguments["content"])
        if call.name == "run_test":
            evidence["command"] = call.arguments["command"]
            if state.completion is not None and state.completion.kind is TaskKind.TEST_REPAIR:
                # 测试前后都核对版本，测试期间发生的变化也会使这次证据失效。
                evidence.update(
                    workspace_version=test_version,
                    valid=test_version is not None and test_version == self._test_version(),
                )
        state.evidence.append(evidence)
