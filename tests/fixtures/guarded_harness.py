from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model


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
