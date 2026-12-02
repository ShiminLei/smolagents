"""Run data and the exclusive lease used when restoring it."""

import fcntl
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .checkpoint import Checkpoint
from .completion import CompletionSpec, TaskKind


class StopReason(str, Enum):
    MAX_STEPS = "MAX_STEPS"
    TOKEN_BUDGET = "TOKEN_BUDGET"
    TOKEN_USAGE_UNAVAILABLE = "TOKEN_USAGE_UNAVAILABLE"
    INTERRUPTED = "INTERRUPTED"
    UNKNOWN_RESULT = "UNKNOWN_RESULT"
    WORKSPACE_CHANGED = "WORKSPACE_CHANGED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"


@dataclass
class StepState:
    number: int
    calls: list[dict]
    model_output: str | None = None
    observations: list[str] = field(default_factory=list)
    error: str | None = None
    final: bool = False
    answer: Any = None
    tokens: int | None = None


@dataclass
class RunState:
    id: str
    task: str
    plan: list[str]
    max_steps: int
    workspace_version: str | None
    max_tokens: int | None = None
    completion: CompletionSpec | None = None
    baseline_files: dict[str, str] = field(default_factory=dict)
    status: str = "RUNNING"
    stop_reason: str | None = None
    steps: list[StepState] = field(default_factory=list)
    current: StepState | None = None
    gate: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    in_flight: str | None = None

    def to_dict(self) -> dict:
        return {"version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "RunState":
        if data.pop("version") != 1:
            raise ValueError("Unsupported checkpoint version.")
        data["steps"] = [StepState(**step) for step in data["steps"]]
        if data["current"] is not None:
            data["current"] = StepState(**data["current"])
        if (spec := data.get("completion")) is not None:
            data["completion"] = CompletionSpec(
                TaskKind(spec["kind"]), spec["report_path"], tuple(spec["required_tests"])
            )
        return cls(**data)


class StateStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def run_dir(self, run_id: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
            raise ValueError("Invalid run ID.")
        return self.root / run_id

    @contextmanager
    def lease(self, run_id: str, *, create: bool = False) -> Iterator[None]:
        path = self.run_dir(run_id)
        if create:
            path.mkdir(mode=0o700)
        with (path / "run.lock").open("a") as lock:
            # 同一 Run 同时只允许一个进程推进，第二个进程拿到锁后重新读取状态。
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def save(self, state: RunState) -> None:
        Checkpoint(self.run_dir(state.id) / "checkpoint.json").save(state.to_dict())

    def load(self, run_id: str) -> RunState:
        state = RunState.from_dict(Checkpoint(self.run_dir(run_id) / "checkpoint.json").load())
        if state.id != run_id:
            raise ValueError("The checkpoint does not match the requested run.")
        return state
