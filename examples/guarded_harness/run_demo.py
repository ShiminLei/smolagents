"""Reproduce a test repair with an Ollama model and three separate CLI processes."""

import argparse
import ast
import difflib
import json
import os
import sys
from pathlib import Path

from guarded_harness import CompletionSpec, Harness, Sandbox, TaskKind
from guarded_harness.state_store import StateStore
from smolagents import OpenAIModel
from smolagents.models import ChatMessage, MessageRole


TARGET = "calculator.py"
BEFORE = "def add(left, right):\n    return left - right\n"
AFTER = "def add(left, right):\n    return left + right\n"
TEST = "from calculator import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
TASK = (
    "Repair the failing test in the small calculator repository. "
    "First use read_file to inspect calculator.py. "
    "Make the smallest correction by requesting write_file with path calculator.py "
    "and the complete corrected file contents, preserving the exact signature def add(left, right). Wait for approval. "
    "After the write succeeds, call run_test with command unit. "
    "Once the test passes, call final_answer alone."
)


class DemoModel(OpenAIModel):
    def generate(self, messages, **kwargs):
        # 小模型按真实工具反馈选择下一步。简短的系统提示减少同一轮输出多个工具调用。
        system = ChatMessage(
            role=MessageRole.SYSTEM,
            content=(
                "Repair the Python bug by calling exactly one tool per response. "
                "Wait for its observation before choosing the next tool. "
                "Use read_file to inspect the source, write_file to propose a fix, "
                "run_test to verify after a successful write, and final_answer only after the test passes. "
                "Use the latest observations to avoid repeating tools that already succeeded. "
                "A write_file observation containing the file path means the approved write succeeded. "
                "After that observation your next response calls only run_test with command unit. "
                "If the run_test observation has exit_code 0 your next response calls only final_answer. "
                "Use a native tool call. For the final answer, supply the answer field as a short string."
            ),
        )
        return super().generate([system, *messages[1:]], **kwargs)


def append_event(output: Path, phase: str, **fields) -> None:
    event = {"phase": phase, "pid": os.getpid(), **fields}
    with (output / "timeline.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(json.dumps(event, ensure_ascii=False))


def proposal_matches_fixture(pending: dict) -> bool:
    if pending.get("status") != "WAITING_APPROVAL" or pending.get("tool") != "write_file":
        return False
    proposal = pending["arguments"]
    if proposal["path"] != TARGET:
        return False
    try:
        return ast.dump(ast.parse(proposal["content"])) == ast.dump(ast.parse(AFTER))
    except SyntaxError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the synthetic repo and run records.")
    parser.add_argument("phase", choices=["start", "approve", "resume"])
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    output = args.output.resolve()
    repo, state_dir = output / "repo", output / "state"
    session_file = output / "session.json"

    if args.phase == "start":
        output.mkdir(parents=True)
        repo.mkdir()
        (repo / TARGET).write_text(BEFORE, encoding="utf-8")
        (repo / "test_calculator.py").write_text(TEST, encoding="utf-8")
        session = {"model": args.model, "port": args.port}
    else:
        session = json.loads(session_file.read_text(encoding="utf-8"))

    sandbox = Sandbox(
        repo, test_commands={"unit": [sys.executable, "-m", "pytest", "-p", "no:phoenix", "-q", "test_calculator.py"]}
    )
    model = DemoModel(
        model_id=session["model"],
        api_base=f"http://127.0.0.1:{session['port']}/v1",
        api_key="ollama",
        flatten_messages_as_text=True,
        temperature=0,
        max_tokens=3072,
        client_kwargs={"timeout": 60.0, "max_retries": 0},
    )
    harness = Harness([], model, sandbox=sandbox, state_dir=state_dir, max_steps=12)
    if args.phase == "start":
        initial = sandbox.run_test("unit")
        append_event(output, "baseline", model=session["model"], test=initial)
        if initial["status"] != "EXITED" or initial["exit_code"] != 1:
            raise SystemExit("Expected the synthetic test to fail before repair.")
        pending = harness.run(
            TASK,
            plan=["Inspect the calculator.", "Propose the smallest correction.", "Run the test."],
            completion=CompletionSpec(TaskKind.TEST_REPAIR, required_tests=("unit",)),
        )
        session["run_id"] = harness.run_id
        session_file.write_text(json.dumps(session), encoding="utf-8")
        append_event(output, "start", run_id=harness.run_id, result=pending)
        if not isinstance(pending, dict) or pending.get("status") != "WAITING_APPROVAL":
            raise SystemExit("Expected the model to pause at a write request.")
        return

    run_id = session["run_id"]
    store = StateStore(state_dir)
    if args.phase == "approve":
        pending = harness.resume(run_id)
        if not isinstance(pending, dict) or not proposal_matches_fixture(pending):
            raise SystemExit("Approval rejected: the demo accepts only the expected synthetic calculator edit.")
        result = harness.approve(pending["approval_id"], run_id=run_id, actor="demo_operator")
        append_event(output, "approve", run_id=run_id, tool_call_id=pending["tool_call_id"], result=result)
        if result != TARGET:
            raise SystemExit("The approved write did not complete.")
        return

    result = harness.resume(run_id)
    state = store.load(run_id)
    append_event(output, "resume", run_id=run_id, status=state.status, result=result, evidence=state.evidence)
    if state.status != "COMPLETED":
        raise SystemExit(f"The demo did not complete: {state.status} ({state.stop_reason}).")
    updated = (repo / TARGET).read_text(encoding="utf-8")
    change = difflib.unified_diff(
        BEFORE.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{TARGET}",
        tofile=f"b/{TARGET}",
    )
    patch = "".join(line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in change)
    (output / "repair.diff").write_text(patch, encoding="utf-8")


if __name__ == "__main__":
    main()
