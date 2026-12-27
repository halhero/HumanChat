"""Check the model input window including visible tools and reserved output."""

from langchain.agents.structured_output import AutoStrategy, OutputToolBinding, ProviderStrategy, ToolStrategy
from langchain_core.utils.function_calling import convert_to_openai_tool

from human_chat.token_count import payload_tokens


class RequestBudgetError(ValueError):
    pass


def _input_tokens(payload, response_format):
    if response_format is None:
        return payload_tokens(payload)
    if isinstance(response_format, ProviderStrategy):
        return payload_tokens({**payload, **response_format.to_model_kwargs()})
    if isinstance(response_format, ToolStrategy):
        outputs = [convert_to_openai_tool(OutputToolBinding.from_schema_spec(spec).tool)
                   for spec in response_format.schema_specs]
        return payload_tokens({**payload, "tools": [*payload["tools"], *outputs]})
    # LangChain chooses one strategy at bind time, never both.
    schema = response_format.schema if isinstance(response_format, AutoStrategy) else response_format
    return max(_input_tokens(payload, ProviderStrategy(schema)), _input_tokens(payload, ToolStrategy(schema)))


def fits_request_budget(messages, schemas, settings, *, response_format=None):
    # ToolMessage.artifact belongs to the host and is never part of the model input.
    payload = {"messages": [m.model_dump(mode="json", exclude={"artifact"}) for m in messages], "tools": schemas}
    return _input_tokens(payload, response_format) + 128 <= settings.chat_context_tokens - settings.chat_output_tokens


def check_request_budget(messages, schemas, settings, *, response_format=None):
    if not fits_request_budget(messages, schemas, settings, response_format=response_format):
        raise RequestBudgetError("Model messages and tool definitions exceed the chat input budget")
