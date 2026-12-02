"""Workspace file access and preconfigured test commands."""

import hashlib
import os
import selectors
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from smolagents.tools import Tool, tool


class SandboxError(ValueError):
    """An operation fell outside the configured execution boundary."""


@dataclass(frozen=True)
class WorkspaceSnapshot:
    version: str
    files: dict[str, str]


class Sandbox:
    """Limit repository tools to one workspace and host-configured test commands."""

    TOOL_NAMES = frozenset({"read_file", "write_file", "run_test"})
    _SENSITIVE = {".git", ".agents", ".codex", ".aws", ".ssh", ".venv", ".hg", ".svn"}
    _DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def __init__(
        self,
        root: Path,
        *,
        test_commands: Mapping[str, Sequence[str]] | None = None,
        timeout: float = 30,
        max_file_bytes: int = 1_000_000,
        max_output_bytes: int = 32_768,
    ):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("The workspace root must be a directory.")
        if timeout <= 0 or max_file_bytes <= 0 or max_output_bytes <= 0:
            raise ValueError("Sandbox limits must be positive.")
        self.timeout = timeout
        self.max_file_bytes = max_file_bytes
        self.max_output_bytes = max_output_bytes
        self._commands = {}
        for name, argv in (test_commands or {}).items():
            if isinstance(argv, str) or not argv or not Path(argv[0]).is_absolute():
                raise ValueError("Configure each test command with an absolute executable and an argument list.")
            self._commands[name] = tuple(argv)

    @contextmanager
    def _parent(self, path: str) -> Iterator[tuple[int, str]]:
        parts = path.split("/")
        if any(part in {"", ".", ".."} or "\0" in part for part in parts):
            raise SandboxError("Expected a relative workspace path without traversal.")
        if any(part.casefold() in self._SENSITIVE or part.casefold().startswith(".env") for part in parts):
            raise SandboxError("The path contains a sensitive workspace name.")

        # 每级目录都从已经打开的父目录查找，避免检查后又按原字符串跟随软链接。
        fd = os.open(self.root, self._DIRECTORY_FLAGS)
        try:
            for part in parts[:-1]:
                child_fd = os.open(part, self._DIRECTORY_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child_fd
            yield fd, parts[-1]
        finally:
            os.close(fd)

    @contextmanager
    def _file(self, path: str, flags: int) -> Iterator[int]:
        try:
            with self._parent(path) as (parent_fd, name):
                fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent_fd)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise SandboxError("Only regular files with one link are allowed.")
                    if info.st_size > self.max_file_bytes:
                        raise SandboxError("The workspace file exceeds the size limit.")
                    yield fd
                finally:
                    os.close(fd)
        except OSError as error:
            raise SandboxError(f"Workspace path is unavailable: {error.strerror}.") from error

    def _read(self, fd: int) -> bytes:
        with os.fdopen(os.dup(fd), "rb") as stream:
            data = stream.read(self.max_file_bytes + 1)
        if len(data) > self.max_file_bytes:
            raise SandboxError("The workspace file exceeds the size limit.")
        return data

    def check_read(self, path: str) -> None:
        with self._file(path, os.O_RDONLY):
            pass

    def read_file(self, path: str) -> str:
        with self._file(path, os.O_RDONLY) as fd:
            try:
                return self._read(fd).decode("utf-8")
            except UnicodeDecodeError as error:
                raise SandboxError("Only UTF-8 text files can be read.") from error

    def write_version(self, path: str, content: str) -> str | None:
        if len(content.encode("utf-8")) > self.max_file_bytes:
            raise SandboxError("The proposed content exceeds the file size limit.")
        try:
            with self._file(path, os.O_RDONLY) as fd:
                return hashlib.sha256(self._read(fd)).hexdigest()
        except SandboxError as error:
            if not isinstance(error.__cause__, FileNotFoundError):
                raise
            # 文件可以不存在，父目录必须已存在并通过同样的路径检查。
            try:
                with self._parent(path):
                    return None
            except OSError as parent_error:
                raise SandboxError("The target parent directory is unavailable.") from parent_error

    def write_file(self, path: str, content: str) -> str:
        data = content.encode("utf-8")
        if len(data) > self.max_file_bytes:
            raise SandboxError("The proposed content exceeds the file size limit.")
        with self._file(path, os.O_WRONLY | os.O_CREAT) as fd:
            # 先检查实际打开的文件，再截断。O_TRUNC 会在检查之前改动文件。
            os.ftruncate(fd, 0)
            with os.fdopen(os.dup(fd), "wb") as stream:
                stream.write(data)
        return path

    @property
    def test_command_names(self) -> tuple[str, ...]:
        return tuple(self._commands)

    def check_command(self, command: str) -> None:
        if command not in self._commands:
            raise SandboxError("The test command is not in the allowlist.")

    def workspace_version(self) -> str:
        return self.workspace_snapshot().version

    def workspace_snapshot(self) -> WorkspaceSnapshot:
        """Fingerprint the workspace and its individual regular files."""
        ignored = self._SENSITIVE | {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
        digest = hashlib.sha256(os.fsencode(self.root))
        digest.update(repr(sorted(self._commands.items())).encode())
        versions = {}
        for directory, folders, files, fd in os.fwalk(self.root, follow_symlinks=False):
            entries = sorted(name for name in folders + files if name.casefold() not in ignored)
            folders[:] = sorted(name for name in folders if name.casefold() not in ignored)
            for name in entries:
                path = Path(directory, name).relative_to(self.root)
                metadata = os.stat(name, dir_fd=fd, follow_symlinks=False)
                entry = hashlib.sha256()
                if stat.S_ISLNK(metadata.st_mode):
                    entry.update(os.fsencode(os.readlink(name, dir_fd=fd)))
                elif stat.S_ISREG(metadata.st_mode):
                    file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                    with os.fdopen(file_fd, "rb") as stream:
                        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                            raise SandboxError("The workspace changed while fingerprinting it.")
                        for chunk in iter(lambda: stream.read(128 * 1024), b""):
                            entry.update(chunk)
                    versions[path.as_posix()] = entry.hexdigest()
                digest.update(os.fsencode(path) + b"\0" + str(metadata.st_mode).encode() + b"\0" + entry.digest())
        return WorkspaceSnapshot(digest.hexdigest(), versions)

    def run_test(self, command: str, *, cancel: Event | None = None) -> dict:
        self.check_command(command)
        if cancel is not None and cancel.is_set():
            return {"status": "CANCELLED", "exit_code": None, "output": "", "truncated": False}

        argv = self._commands[command]
        # 参数来自可信配置。独立进程组让超时和取消能同时清理测试及其子进程。
        with (
            tempfile.TemporaryDirectory(prefix="harness-pyc-") as cache_dir,
            subprocess.Popen(
                argv,
                cwd=self.root,
                env={
                    "PATH": os.defpath,
                    "LC_ALL": "C",
                    "PYTHONIOENCODING": "utf-8",
                    # 避免同一秒内等长编辑时，Python 测试读到工作区的旧字节码。
                    "PYTHONPYCACHEPREFIX": cache_dir,
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process,
        ):
            assert process.stdout is not None
            output = bytearray()
            truncated = False
            status = "EXITED"
            deadline = time.monotonic() + self.timeout
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while selector.get_map() or process.poll() is None:
                        if cancel is not None and cancel.is_set():
                            status = "CANCELLED"
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            status = "TIMED_OUT"
                            break
                        interval = min(remaining, 0.05)
                        if not selector.get_map():
                            time.sleep(interval)
                            continue
                        for key, _ in selector.select(interval):
                            chunk = os.read(key.fd, 16_384)
                            if not chunk:
                                selector.unregister(key.fileobj)
                            available = self.max_output_bytes - len(output)
                            output.extend(chunk[:available])
                            truncated |= len(chunk) > available
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        return {
            "status": status,
            "exit_code": process.returncode,
            "output": output.decode("utf-8", errors="replace"),
            "truncated": truncated,
        }

    def tools(self, *, cancel: Event) -> list[Tool]:
        @tool
        def read_file(path: str) -> str:
            """Read a UTF-8 workspace file.

            Args:
                path: Relative workspace file path.
            """
            return self.read_file(path)

        @tool
        def write_file(path: str, content: str) -> str:
            """Replace a workspace text file after approval.

            Args:
                path: Relative workspace file path.
                content: Complete replacement text.
            """
            return self.write_file(path, content)

        @tool
        def run_test(command: str) -> dict:
            """Run one of the configured test commands.

            Args:
                command: A configured command name.
            """
            return self.run_test(command, cancel=cancel)

        if self._commands:
            run_test.description += f" Available commands: {', '.join(self._commands)}."
        return [read_file, write_file, run_test]
