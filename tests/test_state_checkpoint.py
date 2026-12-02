import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from guarded_harness import Harness, Sandbox
from guarded_harness.state_store import StateStore
from tests.fixtures.guarded_harness import ScriptedModel, make_call


def test_checkpoint_captures_plan_steps_budget_evidence_and_pending_write(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("before")
    state_dir = tmp_path / "runs"
    model = ScriptedModel(
        [make_call("read", "read_file", path="example.py")],
        [make_call("write", "write_file", path="example.py", content="after")],
    )
    harness = Harness([], model, sandbox=Sandbox(root), state_dir=state_dir, max_steps=4)

    pending = harness.run("Fix example.py", plan=["Read", "Write"])
    state = StateStore(state_dir).load(pending["run_id"])

    assert state.status == "WAITING_APPROVAL"
    assert state.plan == ["Read", "Write"]
    assert state.max_steps == 4
    assert state.steps[0].number == 1
    assert state.current.number == 2
    assert state.evidence[0]["tool_call_id"] == "read"
    assert state.gate["pending"]["id"] == pending["approval_id"]
    assert state.in_flight is None


CHILD = """
import json
import os
import sys
from pathlib import Path

from guarded_harness import Harness, Sandbox
from tests.fixtures.guarded_harness import ScriptedModel, make_call

mode, root, state_dir, run_id, approval_id = sys.argv[1:]
sandbox = Sandbox(Path(root))
original_write = sandbox.write_file

if mode == 'crash_after_write':
    def crash_after_write(path, content):
        original_write(path, content)
        os._exit(71)

    sandbox.write_file = crash_after_write

model = ScriptedModel([make_call("finish", "final_answer", answer="done")])
harness = Harness([], model, sandbox=sandbox, state_dir=Path(state_dir))
if mode in {'approve', 'crash_after_write'}:
    result = harness.approve(approval_id, run_id=run_id)
else:
    result = harness.resume(run_id)
    observations = model.inputs[0][-1].content[0]["text"] if model.inputs else None
    print(json.dumps({"result": result, "observations": observations}))
    sys.exit(0)
print(json.dumps({"result": result}))
"""


def pending_write(tmp_path, *, suffix=(), max_steps=3):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("before")
    state_dir = tmp_path / "runs"
    model = ScriptedModel([make_call("write", "write_file", path="example.py", content="after"), *suffix])
    harness = Harness([], model, sandbox=Sandbox(root), state_dir=state_dir, max_steps=max_steps)
    pending = harness.run("Fix example.py")
    return root, state_dir, pending


def child(mode, root, state_dir, pending):
    return subprocess.run(
        [sys.executable, "-c", CHILD, mode, str(root), str(state_dir), pending["run_id"], pending["approval_id"]],
        capture_output=True,
        text=True,
        timeout=10,
    )


def child_result(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_cross_process_resume_does_not_repeat_approved_write(tmp_path):
    root, state_dir, pending = pending_write(tmp_path, suffix=[make_call("later", "read_file", path="example.py")])
    run_id = pending["run_id"]

    assert child_result(child("approve", root, state_dir, pending))["result"] == "example.py"
    paused = StateStore(state_dir).load(run_id)
    assert paused.current.number == 1
    assert len(paused.current.observations) == 1
    assert paused.gate["consecutive"] == 1

    outcome = child_result(child("resume", root, state_dir, pending))
    assert outcome["result"] == "done"
    assert "Call id: later\nafter" in outcome["observations"]
    state = StateStore(state_dir).load(run_id)
    assert state.status == "COMPLETED"
    assert state.max_steps == 3
    assert [step.number for step in state.steps] == [1, 2]
    assert [item["tool"] for item in state.evidence] == ["write_file", "read_file"]
    replay = child_result(child("approve", root, state_dir, pending))["result"]
    assert replay["code"] == "APPROVAL_USED"


def test_crash_after_write_reports_unknown_result_and_never_replays(tmp_path):
    root, state_dir, pending = pending_write(tmp_path)
    run_id = pending["run_id"]

    interrupted = child("crash_after_write", root, state_dir, pending)
    assert interrupted.returncode == 71, interrupted.stderr
    assert (root / "example.py").read_text() == "after"
    assert StateStore(state_dir).load(run_id).in_flight == "write"

    outcome = child_result(child("resume", root, state_dir, pending))
    assert outcome["result"]["status"] == "UNKNOWN_RESULT"
    assert outcome["observations"] is None
    assert child_result(child("approve", root, state_dir, pending))["result"]["status"] == "UNKNOWN_RESULT"
    assert (root / "example.py").read_text() == "after"


def test_workspace_change_invalidates_old_evidence_and_approval(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("before")
    (root / "other.py").write_text("original")
    state_dir = tmp_path / "runs"
    model = ScriptedModel(
        [make_call("read", "read_file", path="other.py")],
        [make_call("write", "write_file", path="example.py", content="after")],
    )
    harness = Harness([], model, sandbox=Sandbox(root), state_dir=state_dir)
    pending = harness.run("Fix example.py")
    (root / "other.py").write_text("edited")

    outcome = child_result(child("resume", root, state_dir, pending))
    assert outcome["result"]["status"] == "WORKSPACE_CHANGED"
    assert outcome["observations"] is None
    assert (root / "example.py").read_text() == "before"
    state = StateStore(state_dir).load(pending["run_id"])
    assert state.gate["pending"] is None
    assert not state.evidence[0]["valid"]


def test_resume_keeps_consumed_round_budget(tmp_path):
    root, state_dir, pending = pending_write(tmp_path, max_steps=1)

    assert child_result(child("approve", root, state_dir, pending))["result"] == "example.py"
    outcome = child_result(child("resume", root, state_dir, pending))
    assert outcome["result"]["stop_reason"] == "MAX_STEPS"
    assert outcome["observations"] is None


def test_concurrent_processes_can_consume_an_approval_only_once(tmp_path):
    root, state_dir, pending = pending_write(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        requests = [executor.submit(child, "approve", root, state_dir, pending) for _ in range(2)]
        results = [child_result(request.result())["result"] for request in requests]

    assert sum(result == "example.py" for result in results) == 1
    assert next(result for result in results if isinstance(result, dict))["code"] == "APPROVAL_USED"
    state = StateStore(state_dir).load(pending["run_id"])
    assert len(state.evidence) == 1


def test_interrupt_and_resume_preserve_consecutive_action_count(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("before")
    state_dir = tmp_path / "runs"

    class InterruptedModel(ScriptedModel):
        def generate(self, *args, **kwargs):
            if len(self.inputs) == 2:
                raise KeyboardInterrupt
            return super().generate(*args, **kwargs)

    model = InterruptedModel(
        [make_call("first", "read_file", path="example.py")],
        [make_call("second", "read_file", path="example.py")],
    )
    original = Harness([], model, sandbox=Sandbox(root), state_dir=state_dir)
    interrupted = original.run("Read example.py")
    assert interrupted["status"] == "INTERRUPTED"

    resumed_model = ScriptedModel(
        [make_call("third", "read_file", path="example.py")],
        [make_call("finish", "final_answer", answer="done")],
    )
    resumed = Harness([], resumed_model, sandbox=Sandbox(root), state_dir=state_dir)
    assert resumed.resume(interrupted["run_id"]) == "done"
    assert "REPEATED_ACTION" in resumed_model.inputs[1][-1].content[0]["text"]
