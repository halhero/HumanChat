"""Shared deterministic model and tool-discovery fixtures."""

import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage

import human_chat.application as application_module
from human_chat.agent.request_understanding import TriageDecision


class FakeChatModel:
    def __init__(self, responses, structured_responses=None):
        self._responses = list(responses)
        self._structured_responses = list(structured_responses or [])
        self.calls = []
        self.structured_calls = []
        self.bound_tools = []
        self.visible_tools = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        self.visible_tools.append([t["function"]["name"] if isinstance(t, dict) else t.name for t in tools])
        return self

    def invoke(self, messages, config=None, **kwargs):
        self.calls.append(list(messages))
        return self._responses.pop(0)

    def with_structured_output(self, schema, *, method=None):
        parent = self

        class StructuredModel:
            def invoke(self, messages, **kwargs):
                parent.structured_calls.append((schema, list(messages)))
                if parent._structured_responses:
                    result = parent._structured_responses.pop(0)
                    if isinstance(result, Exception):
                        raise result
                    return result
                payload = json.loads(messages[-1].content)
                if schema is TriageDecision:
                    return {
                        "outcome": "resolved",
                        "resolved_request": payload["current_user_input"],
                        "execution_mode": "react",
                    }
                raise AssertionError("unexpected structured model call")

        return StructuredModel()


def discover(query="lookup", call_id="discover"):
    return AIMessage(content="", tool_calls=[{"name": "search_tools", "id": call_id, "args": {"query": query}}])


def stub_embeddings(monkeypatch):
    monkeypatch.setattr(application_module, "create_embeddings",
                        lambda settings: SimpleNamespace(embed_documents=lambda texts: [[1.0]] * len(texts)))


class AssessmentModel:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.result
