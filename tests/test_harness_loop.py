import pytest

from guarded_harness import Harness
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model
from smolagents.tools import tool


class ScriptedModel(Model):
    def __init__(self, *batches):
        super().__init__()
        self.batches = iter(batches)
        self.inputs = []

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None):
        # 每轮返回预设调用，并保存模型实际看到的消息，方便检查工具反馈。
        self.inputs.append(messages)
        return ChatMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=next(self.batches))


def make_call(call_id, name, **arguments):
    return ChatMessageToolCall(
        id=call_id, type="function", function=ChatMessageToolCallFunction(name=name, arguments=arguments)
    )


@pytest.fixture
def recording_harness():
    # 分别记录进入分发入口和实际执行工具的事件，便于验证执行顺序。
    events = []

    @tool
    def read_label(label: str) -> str:
        """Return the requested label.

        Args:
            label: The label to read.
        """
        events.append(("handler", label))
        return f"Read {label}"

    class RecordingHarness(Harness):
        def _dispatch(self, call):
            events.append(("dispatch", call.id))
            return super()._dispatch(call)

    return lambda model: RecordingHarness([read_label], model), events


def test_harness_dispatches_in_model_order_and_returns_observations(recording_harness):
    make_harness, events = recording_harness
    # 故意让 call_z 排在 call_a 前面，验证执行顺序取自模型响应。
    model = ScriptedModel(
        [make_call("call_z", "read_label", label="first"), make_call("call_a", "read_label", label="second")],
        [make_call("call_final", "final_answer", answer="done")],
    )

    assert make_harness(model).run("Read two labels") == "done"
    assert events == [
        ("dispatch", "call_z"),
        ("handler", "first"),
        ("dispatch", "call_a"),
        ("handler", "second"),
        ("dispatch", "call_final"),
    ]
    observation = model.inputs[1][-1].content[0]["text"]
    assert "Call id: call_z\nRead first\nCall id: call_a\nRead second" in observation


def test_harness_keeps_the_id_of_a_failed_call(recording_harness):
    make_harness, events = recording_harness
    # 第二条调用没传必填的 label，检查失败结果是否跟在正确的 ID 后面。
    model = ScriptedModel(
        [make_call("call_ok", "read_label", label="first"), make_call("call_failed", "read_label")],
        [make_call("call_final", "final_answer", answer="done")],
    )

    assert make_harness(model).run("Read labels") == "done"
    assert events == [
        ("dispatch", "call_ok"),
        ("handler", "first"),
        ("dispatch", "call_failed"),
        ("dispatch", "call_final"),
    ]
    observation = model.inputs[1][-1].content[0]["text"]
    assert "Call id: call_ok\nRead first\nCall id: call_failed\nError:" in observation


@pytest.mark.parametrize(
    ("second_call", "error"),
    [
        (make_call("call_final", "final_answer", answer="too early"), "Call final_answer on its own."),
        (
            make_call("call_read", "read_label", label="second"),
            "Tool calls in the same response must have unique IDs.",
        ),
    ],
)
def test_harness_rejects_invalid_batches_before_dispatching(recording_harness, second_call, error):
    make_harness, events = recording_harness
    # 第一条调用本身有效，用它验证整批被拒绝时没有任何工具提前执行。
    model = ScriptedModel(
        [make_call("call_read", "read_label", label="first"), second_call],
        [make_call("call_retry", "final_answer", answer="done")],
    )

    assert make_harness(model).run("Read a label") == "done"
    assert events == [("dispatch", "call_retry")]
    assert error in model.inputs[1][-1].content[0]["text"]
