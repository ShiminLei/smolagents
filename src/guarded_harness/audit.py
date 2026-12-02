"""Append-only audit events for a Harness run."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path, run_id: str):
        self.path = path
        self.run_id = run_id

    def record(
        self,
        rule: str,
        decision: str,
        *,
        actor: str,
        tool_call_id: str | None = None,
        step: int | None = None,
        tool: str | None = None,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "tool_call_id": tool_call_id,
            "step": step,
            "tool": tool,
            "rule": rule,
            "decision": decision,
            "actor": actor,
        }
        # 写入方持有 Run 的进程间锁。日志只追加决策元数据，不复制源码或补丁正文。
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
