import json
import sys

import pytest

from guarded_harness import Harness, Sandbox
from smolagents.tools import tool
from tests.fixtures.guarded_harness import ScriptedModel, make_call


@pytest.fixture
def recorded_tool():
    calls = []

    @tool
    def record(value: str) -> str:
        """Record one value.

        Args:
            value: The value to record.
        """
        calls.append(value)
        return value

    return record, calls


def final_call():
    return [make_call("finish", "final_answer", answer="done")]


def last_denial(model):
    observation = model.inputs[-1][-1].content[0]["text"]
    return json.loads(observation.rsplit("Error: ", 1)[1])


@pytest.mark.parametrize("arguments", [{}, {"value": 123}, {"value": "ok", "extra": True}])
def test_invalid_arguments_never_reach_handler(recorded_tool, arguments):
    record, calls = recorded_tool
    model = ScriptedModel([make_call("bad", "record", **arguments)], final_call())

    assert Harness([record], model).run("Record a value") == "done"
    assert calls == []
    assert last_denial(model)["code"] == "INVALID_ARGUMENTS"
    assert last_denial(model)["tool_call_id"] == "bad"


def test_disallowed_tool_never_reaches_handler(recorded_tool):
    record, calls = recorded_tool
    model = ScriptedModel([make_call("denied", "record", value="test")], final_call())

    Harness([record], model, allowed_tools=set()).run("Record a value")

    assert calls == []
    assert last_denial(model)["code"] == "TOOL_NOT_ALLOWED"


def test_third_consecutive_identical_action_is_denied(recorded_tool):
    record, calls = recorded_tool
    model = ScriptedModel(
        [make_call("first", "record", value="same")],
        [make_call("second", "record", value="same")],
        [make_call("third", "record", value="same")],
        final_call(),
    )

    Harness([record], model).run("Record values")

    assert calls == ["same", "same"]
    assert last_denial(model)["code"] == "REPEATED_ACTION"
    assert last_denial(model)["tool_call_id"] == "third"


def test_write_pauses_and_approval_runs_only_that_write_once(tmp_path, recorded_tool):
    record, calls = recorded_tool
    target = tmp_path / "example.py"
    target.write_text("before")
    model = ScriptedModel(
        [
            make_call("write", "write_file", path=target.name, content="after"),
            make_call("later", "record", value="later"),
        ]
    )
    harness = Harness([record], model, sandbox=Sandbox(tmp_path))

    pending = harness.run("Fix example.py")
    assert pending["status"] == "WAITING_APPROVAL"
    assert pending["tool_call_id"] == "write"
    assert target.read_text() == "before"
    assert calls == []
    assert len(model.inputs) == 1
    assert harness.approve("wrong")["code"] == "UNKNOWN_APPROVAL"

    assert harness.approve(pending["approval_id"]) == target.name
    assert target.read_text() == "after"
    assert calls == []
    target.write_text("manual change")
    replay = harness.approve(pending["approval_id"])
    assert replay["code"] == "APPROVAL_USED"
    assert replay["tool_call_id"] == "write"
    assert target.read_text() == "manual change"


def test_approval_is_stale_after_target_changes(tmp_path):
    target = tmp_path / "example.py"
    target.write_text("before")
    model = ScriptedModel([make_call("write", "write_file", path=target.name, content="after")])
    harness = Harness([], model, sandbox=Sandbox(tmp_path))

    pending = harness.run("Fix example.py")
    target.write_text("manual change")

    assert harness.approve(pending["approval_id"])["code"] == "STALE_APPROVAL"
    assert target.read_text() == "manual change"


def test_allowed_test_command_returns_real_output_to_model(tmp_path):
    sandbox = Sandbox(tmp_path, test_commands={"unit": [sys.executable, "-c", "print('test evidence')"]})
    model = ScriptedModel([make_call("unit_call", "run_test", command="unit")], final_call())

    assert Harness([], model, sandbox=sandbox).run("Run the tests") == "done"
    observation = model.inputs[1][-1].content[0]["text"]
    assert "Call id: unit_call" in observation
    assert "test evidence" in observation
    assert "'exit_code': 0" in observation


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("write_file", {"path": "artifacts/../../.env", "content": "unapproved"}),
        ("read_file", {"path": ".git/config"}),
        ("read_file", {"path": "linked.txt"}),
        ("run_test", {"command": "unconfigured"}),
    ],
)
def test_boundary_rejection_never_reaches_sandbox_handler(tmp_path, monkeypatch, name, arguments):
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    (tmp_path / "linked.txt").symlink_to(secret)
    sandbox = Sandbox(tmp_path)
    calls = []
    monkeypatch.setattr(sandbox, name, lambda **kwargs: calls.append(kwargs))
    model = ScriptedModel([make_call("outside", name, **arguments)], final_call())

    assert Harness([], model, sandbox=sandbox).run("Check the repository") == "done"
    assert calls == []
    assert last_denial(model)["code"] == "SANDBOX_DENIED"
    assert last_denial(model)["tool_call_id"] == "outside"
