import fcntl
import os
import py_compile
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from guarded_harness import Sandbox
from guarded_harness.sandbox import SandboxError


def test_workspace_io_and_symlink_escape(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    (root / "file_link").symlink_to(outside)
    (root / "directory_link").symlink_to(tmp_path, target_is_directory=True)
    sandbox = Sandbox(root)

    assert sandbox.write_version("notes.txt", "hello") is None
    sandbox.write_file("notes.txt", "hello")
    assert sandbox.read_file("notes.txt") == "hello"

    for path in ("../outside.txt", str(outside), "file_link", "directory_link/outside.txt"):
        with pytest.raises(SandboxError):
            sandbox.read_file(path)
        with pytest.raises(SandboxError):
            sandbox.write_file(path, "changed")
    assert outside.read_text() == "outside"


def test_command_environment_and_output_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_TEST_SECRET", "private")
    program = "import os; print(os.getenv('HARNESS_TEST_SECRET')); print('x' * 100000)"
    sandbox = Sandbox(tmp_path, test_commands={"unit": [sys.executable, "-c", program]}, max_output_bytes=64)

    with pytest.raises(SandboxError, match="allowlist"):
        sandbox.run_test("unit --extra")

    result = sandbox.run_test("unit")
    assert result["status"] == "EXITED"
    assert result["exit_code"] == 0
    assert result["truncated"]
    assert result["output"].startswith("None\n")
    assert len(result["output"].encode()) == 64


def test_python_test_runs_current_source_even_with_stale_bytecode(tmp_path):
    source = tmp_path / "solution.py"
    source.write_text("VALUE = 1\n")
    original_time = source.stat()
    py_compile.compile(str(source), doraise=True)
    source.write_text("VALUE = 2\n")
    # 模拟同一时间戳、相同字节数的编辑，使旧 pyc 看起来仍然有效。
    os.utime(source, ns=(original_time.st_atime_ns, original_time.st_mtime_ns))
    command = [sys.executable, "-c", "from solution import VALUE; assert VALUE == 2"]

    result = Sandbox(tmp_path, test_commands={"unit": command}).run_test("unit")

    assert result["exit_code"] == 0, result["output"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_timeout_or_cancellation_kills_test_and_child(tmp_path, cancelled):
    child = (
        "import fcntl, pathlib, time; "
        "lock = open('child.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX); "
        "pathlib.Path('ready').touch(); time.sleep(30)"
    )
    parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}]).wait()"
    sandbox = Sandbox(
        tmp_path,
        test_commands={"unit": [sys.executable, "-c", parent]},
        timeout=5 if cancelled else 1,
    )
    cancel = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(sandbox.run_test, "unit", cancel=cancel)
        if cancelled:
            deadline = time.monotonic() + 4
            while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert (tmp_path / "ready").exists()
            cancel.set()
        result = future.result(timeout=6)

    assert (tmp_path / "ready").exists()
    assert result["status"] == ("CANCELLED" if cancelled else "TIMED_OUT")
    assert result["exit_code"] < 0
    # 子进程持有的锁已释放，验证被终止的包含子进程。
    with (tmp_path / "child.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
