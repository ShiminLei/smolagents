import json

from guarded_harness import Harness, Sandbox
from tests.fixtures.guarded_harness import ScriptedModel, make_call


def test_audit_correlates_denial_approval_sandbox_execution_and_resume(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "example.py").write_text("before")
    state_dir = tmp_path / "runs"
    model = ScriptedModel(
        [make_call("blocked", "read_file", path=".git/config")],
        [make_call("write", "write_file", path="example.py", content="private replacement text")],
        [make_call("finish", "final_answer", answer="done")],
    )
    harness = Harness([], model, sandbox=Sandbox(root), state_dir=state_dir)
    pending = harness.run("Fix example.py")
    run_id = pending["run_id"]
    logfile = state_dir / run_id / "audit.jsonl"
    initial = logfile.read_text()

    assert harness.approve(pending["approval_id"], actor="operator") == "example.py"
    assert harness.resume(run_id) == "done"

    complete = logfile.read_text()
    assert complete.startswith(initial)
    assert "private replacement text" not in complete
    events = [json.loads(line) for line in complete.splitlines()]
    assert {row["run_id"] for row in events} == {run_id}
    denied = next(row for row in events if row["tool_call_id"] == "blocked")
    assert (denied["rule"], denied["decision"], denied["actor"]) == ("SANDBOX_DENIED", "DENIED", "model")
    assert [(row["rule"], row["decision"], row["actor"]) for row in events if row["tool_call_id"] == "write"] == [
        ("approval", "WAITING_APPROVAL", "model"),
        ("approval", "APPROVED", "operator"),
        ("gate", "ALLOWED", "model"),
        ("sandbox", "ALLOWED", "harness"),
        ("execution", "STARTED", "harness"),
        ("execution", "FINISHED", "harness"),
        ("checkpoint", "CALL_SAVED", "harness"),
    ]
    assert any(row["decision"] == "RESTORED" for row in events)
