import json
import sys

from guarded_harness import CompletionSpec, Harness, Sandbox, StopReason, TaskKind
from guarded_harness.state_store import StateStore
from smolagents.monitoring import TokenUsage
from tests.fixtures.guarded_harness import ScriptedModel, make_call


def final(call_id="finish"):
    return [make_call(call_id, "final_answer", answer="done")]


def write(call_id, path, content):
    return [make_call(call_id, "write_file", path=path, content=content)]


def test_model_cannot_finish_without_deliverable_or_fallback(tmp_path):
    sandbox = Sandbox(tmp_path)
    model = ScriptedModel(final())
    harness = Harness([], model, sandbox=sandbox, max_steps=1)

    stopped = harness.run("Review this repository", completion=CompletionSpec(TaskKind.CODE_UNDERSTANDING))

    assert stopped["status"] == "STOPPED"
    assert stopped["stop_reason"] == StopReason.MAX_STEPS
    assert len(model.inputs) == 1


def test_code_report_requires_current_source_evidence_and_survives_resume(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "source.py").write_text("print('example')")
    state_dir = tmp_path / "state"
    sandbox = Sandbox(root)
    model = ScriptedModel(
        [make_call("read", "read_file", path="source.py")],
        write("uncited", "summary.md", "The implementation prints an example."),
        final("no_citation"),
        write("cited", "summary.md", "The implementation in `source.py` prints an example."),
        final(),
    )
    harness = Harness([], model, sandbox=sandbox, state_dir=state_dir)
    completion = CompletionSpec(TaskKind.CODE_UNDERSTANDING, report_path="summary.md")
    pending = harness.run("Explain the code", completion=completion)
    run_id = pending["run_id"]
    assert harness.approve(pending["approval_id"]) == "summary.md"

    pending = harness.resume(run_id)
    assert pending["status"] == "WAITING_APPROVAL"
    assert "Cite at least one current source path" in model.inputs[-1][-1].content[0]["text"]

    resumed = Harness([], model, sandbox=sandbox, state_dir=state_dir)
    assert resumed.approve(pending["approval_id"], run_id=run_id) == "summary.md"
    assert resumed.resume(run_id) == "done"
    assert "`source.py`" in (root / "summary.md").read_text()
    state = StateStore(state_dir).load(run_id)
    assert state.completion == completion
    assert state.status == "COMPLETED"


def test_test_repair_requires_new_successful_test_after_source_changes(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "solution.py"
    source.write_text("VALUE = 0\n")
    (root / "test_solution.py").write_text("from solution import VALUE\n\ndef test_value():\n    assert VALUE > 0\n")
    state_dir = tmp_path / "state"
    # Phoenix 随上游测试依赖安装，但这个合成仓库的 pytest 用例只需要内置插件。
    sandbox = Sandbox(
        root, test_commands={"unit": [sys.executable, "-m", "pytest", "-p", "no:phoenix", "-q", "test_solution.py"]}
    )
    model = ScriptedModel(
        write("fix", source.name, "VALUE = 1\n"),
        [make_call("first_test", "run_test", command="unit")],
        write("refine", source.name, "VALUE = 2\n"),
        final("early_finish"),
        [make_call("fresh_test", "run_test", command="unit")],
        final(),
    )
    harness = Harness([], model, sandbox=sandbox, state_dir=state_dir)

    first = harness.run("Repair the failing test", completion=CompletionSpec(TaskKind.TEST_REPAIR))
    run_id = first["run_id"]
    assert harness.approve(first["approval_id"]) == source.name
    second = harness.resume(run_id)
    assert second["status"] == "WAITING_APPROVAL"
    assert harness.approve(second["approval_id"]) == source.name
    assert harness.resume(run_id) == "done"

    assert "Run unit successfully on the current workspace." in model.inputs[-2][-1].content[0]["text"]
    state = StateStore(state_dir).load(run_id)
    old, fresh = [item for item in state.evidence if item["tool"] == "run_test"]
    assert old["result"]["exit_code"] == fresh["result"]["exit_code"] == 0
    assert not old["valid"]
    assert fresh["valid"]
    assert fresh["workspace_version"] == state.workspace_version
    assert old["workspace_version"] != fresh["workspace_version"]
    audit = [json.loads(line) for line in (state_dir / run_id / "audit.jsonl").read_text().splitlines()]
    assert any(event["rule"] == "INCOMPLETE" and event["decision"] == "DENIED" for event in audit)
    assert any(event["rule"] == "completion" and event["decision"] == "ALLOWED" for event in audit)


def test_test_repair_rejects_no_op_write_even_after_tests_pass(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    sandbox = Sandbox(
        tmp_path, test_commands={"unit": [sys.executable, "-c", "from source import VALUE; assert VALUE == 1"]}
    )
    model = ScriptedModel(
        write("noop", source.name, source.read_text()),
        [make_call("test", "run_test", command="unit")],
        final(),
    )
    harness = Harness([], model, sandbox=sandbox, max_steps=3)

    pending = harness.run("Repair code", completion=CompletionSpec(TaskKind.TEST_REPAIR))
    assert harness.approve(pending["approval_id"]) == source.name
    stopped = harness.resume(pending["run_id"])

    assert stopped["stop_reason"] == StopReason.MAX_STEPS


def test_test_result_is_rejected_if_command_changes_workspace(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n")
    command = [sys.executable, "-c", "from pathlib import Path; Path('side-effect').write_text('changed')"]
    sandbox = Sandbox(tmp_path, test_commands={"unit": command})
    model = ScriptedModel(
        write("edit", source.name, "VALUE = 2\n"),
        [make_call("test", "run_test", command="unit")],
        final(),
    )
    harness = Harness([], model, sandbox=sandbox, max_steps=3)

    pending = harness.run("Repair code", completion=CompletionSpec(TaskKind.TEST_REPAIR))
    assert harness.approve(pending["approval_id"]) == source.name
    assert harness.resume(pending["run_id"])["stop_reason"] == StopReason.MAX_STEPS
    assert (tmp_path / "side-effect").exists()


def test_token_budget_stops_before_final_answer_tool_executes(tmp_path):
    class MeteredModel(ScriptedModel):
        def generate(self, *args, **kwargs):
            response = super().generate(*args, **kwargs)
            response.token_usage = TokenUsage(input_tokens=4, output_tokens=1)
            return response

    model = MeteredModel(final())
    harness = Harness([], model, state_dir=tmp_path, max_tokens=5)

    stopped = harness.run("Return an answer")

    assert stopped["status"] == "STOPPED"
    assert stopped["stop_reason"] == StopReason.TOKEN_BUDGET
    state = StateStore(tmp_path).load(stopped["run_id"])
    assert state.max_tokens == state.current.tokens == 5
    assert not state.current.observations
    assert Harness([], ScriptedModel(), state_dir=tmp_path).resume(stopped["run_id"]) == stopped


def test_missing_token_usage_does_not_bypass_configured_budget():
    harness = Harness([], ScriptedModel(final()), max_tokens=100)

    assert harness.run("Return an answer")["stop_reason"] == StopReason.TOKEN_USAGE_UNAVAILABLE
