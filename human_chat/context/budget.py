"""Check the model input window including visible tools and reserved output."""

from langchain_core.utils.function_calling import convert_to_openai_tool

from human_chat.token_count import payload_tokens


class RequestBudgetError(ValueError):
    pass


def fits_request_budget(messages, schemas, settings):
    payload = {"messages": [m.model_dump(mode="json") for m in messages], "tools": schemas}
    return payload_tokens(payload) + 128 <= settings.chat_context_tokens - settings.chat_output_tokens


def check_request_budget(messages, tools, settings):
    if not fits_request_budget(messages, [convert_to_openai_tool(t) for t in tools], settings):
        raise RequestBudgetError("Model messages and tool definitions exceed the chat input budget")
