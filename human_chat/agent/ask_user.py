"""Ask for user input from the calling tool thread, without interrupting the graph."""

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage

from human_chat.conversation.interactions import UserInputRequest


@tool
def ask_user(question: str, runtime: ToolRuntime[dict]) -> ToolMessage:
    """Ask the user for information that only the user can provide."""
    request = UserInputRequest(runtime.tool_call_id, question)
    result = runtime.context["request_user_input"](request)
    artifact = None
    if result.decision == "respond":
        content = result.message
        artifact = {"question": question, "answer": content}
    elif result.decision == "decline":
        content = "用户拒绝回答本次提问。"
    else:
        content = "提问超时，未收到用户回答。"
    return ToolMessage(content=content, name="ask_user", tool_call_id=request.tool_call_id, artifact=artifact)
