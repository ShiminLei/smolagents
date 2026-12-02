"""Task-specific acceptance checks for a proposed final answer."""

import hashlib
import re
from dataclasses import dataclass, replace
from enum import Enum

from .sandbox import Sandbox, SandboxError, WorkspaceSnapshot


class TaskKind(str, Enum):
    CODE_UNDERSTANDING = "code_understanding"
    TEST_REPAIR = "test_repair"


@dataclass(frozen=True)
class CompletionSpec:
    kind: TaskKind
    report_path: str = "code_report.md"
    required_tests: tuple[str, ...] = ()

    def configured(self, sandbox: Sandbox) -> "CompletionSpec":
        kind = TaskKind(self.kind)
        if kind is TaskKind.CODE_UNDERSTANDING:
            sandbox.write_version(self.report_path, "")
            return replace(self, kind=kind)
        commands = tuple(self.required_tests) or sandbox.test_command_names
        if not commands:
            raise ValueError("Configure at least one test command for a test repair task.")
        for command in commands:
            sandbox.check_command(command)
        return replace(self, kind=kind, required_tests=commands)

    def instructions(self) -> str:
        if self.kind is TaskKind.CODE_UNDERSTANDING:
            return (
                f"Read relevant source files, then write a nonempty report to {self.report_path}. "
                "Cite the workspace-relative paths of source files you actually read."
            )
        tests = ", ".join(self.required_tests)
        return (
            f"Make a repository edit that changes file contents, then successfully run these test commands: {tests}."
        )

    def missing(
        self, sandbox: Sandbox, snapshot: WorkspaceSnapshot, baseline: dict[str, str], evidence: list[dict]
    ) -> list[str]:
        # 对比任务开始时的文件内容，并确认改动确实由这次 Run 审批执行。
        written = {item["result"]: item.get("file_version") for item in evidence if item["tool"] == "write_file"}
        if self.kind is TaskKind.CODE_UNDERSTANDING:
            try:
                report = sandbox.read_file(self.report_path)
            except SandboxError:
                report = ""
            report_hash = text_version(report)
            if (
                written.get(self.report_path) != report_hash
                or not report.strip()
                or snapshot.files.get(self.report_path) != report_hash
                or baseline.get(self.report_path) == report_hash
            ):
                return [f"Write a nonempty report to {self.report_path} during this run."]
            read_paths = (
                item["result"]
                for item in evidence
                if item["tool"] == "read_file"
                and item["result"] != self.report_path
                and snapshot.files.get(item["result"]) == item.get("file_version")
                and item.get("file_version") is not None
            )
            if not any(re.search(rf"(?<![\w./-]){re.escape(path)}(?![\w./-])", report) for path in read_paths):
                return ["Cite at least one current source path that this run read."]
            return []

        missing = []
        if not any(
            version is not None and snapshot.files.get(path) == version and baseline.get(path) != version
            for path, version in written.items()
        ):
            missing.append("Make an approved file change that differs from the starting workspace.")
        latest = {
            item["command"]: item
            for item in evidence
            if item["tool"] == "run_test" and item["workspace_version"] == snapshot.version
        }
        passed = {
            command
            for command, item in latest.items()
            if item["valid"] and item["result"]["status"] == "EXITED" and item["result"]["exit_code"] == 0
        }
        missing.extend(
            f"Run {command} successfully on the current workspace."
            for command in self.required_tests
            if command not in passed
        )
        return missing


def text_version(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
