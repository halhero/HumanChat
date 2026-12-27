"""Batch correction before graph writes, using the installed LangChain response parser."""

import json

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import human_chat.agent.plan_execute.executor as executor
from human_chat.agent.ask_user import ask_user
from human_chat.agent.model_response import StepSubmissionError
from human_chat.agent.state import ChatState
from human_chat.agent.tool_calls import ExecutorReview
from human_chat.config import Settings
from human_chat.context.execution_tools import prepare_execution_tools
from human_chat.execution import PlanStep, StepResultSubmission
from tests.test_execution_calls import _call, _registry


class Model(FakeMessagesListChatModel):
    bindings: list = []
    inputs: list = []
    native_next: bool = False

    def bind_tools(self, tools, **kwargs):
        self.bindings.append([t["function"]["name"] if isinstance(t, dict) else t.name for t in tools])
        if self.native_next:
            self.profile = {"structured_output": True}
        return self

    def _generate(self, messages, **kwargs):
        self.inputs.append(list(messages))
        if len(self.inputs) > len(self.responses):
            raise AssertionError("unexpected model request")
        return super()._generate(messages, **kwargs)


def _submission(key="step", **values):
    return _call(key, "StepResultSubmission", **(values or {"status": "completed", "result": "done"}))


def _reply(*calls, broken=False):
    invalid = [{"name": "write", "args": "{", "id": "broken", "error": "json"}] if broken else []
    return AIMessage(content="", tool_calls=list(calls), invalid_tool_calls=invalid)


def _agent(model, directory, executed, reviews, *, step=True, decision="approve"):
    registry = _registry(executed)
    settings = Settings()
    initial = prepare_execution_tools(registry, directory)
    middleware = [ExecutorReview(registry, settings)]
    if step:
        middleware.append(executor.StepToolLimit(thread_limit=1, exit_behavior="error"))
    agent = create_agent(model, tools=[ask_user], middleware=middleware,
                         response_format=StepResultSubmission if step else None)
    context = {"initial_tools": initial, "work_dir": directory,
               "request_approval": lambda item: reviews.append(item) or decision,
               "check_start": lambda *, approved: None}
    return agent, context


def _run(model, directory, executed, reviews, **kwargs):
    agent, context = _agent(model, directory, executed, reviews, **kwargs)
    messages = [SystemMessage(content=context["initial_tools"].instructions), HumanMessage(content="task")]
    return agent.invoke({"messages": messages}, context=context)


@pytest.mark.parametrize("broken", [False, True])
def test_missing_step_id_before_receipt_and_parse_priority(tmp_path, broken):
    model = Model(responses=[_reply(_submission(None), broken=broken), _reply(_submission())])
    executed, reviews = [], []
    result = _run(model, tmp_path, executed, reviews)
    assert result["structured_response"].result == "done"
    assert not executed and not reviews and len(model.inputs) == 2
    assert model.bindings[0] == model.bindings[1]
    if broken:
        assert "JSON" in model.inputs[1][-1].content
    else:
        assert model.inputs[0] == model.inputs[1]
    assert not any(isinstance(m, AIMessage) and m.tool_calls[0]["id"] is None for m in result["messages"])


@pytest.mark.parametrize("step", [False, True])
def test_invalid_json_then_duplicate_ids_never_dispatched(tmp_path, step):
    action = _call("same", "write", path="a", content="text", purpose="report")
    model = Model(responses=[_reply(action, broken=True), _reply(action, action)])
    executed, reviews = [], []
    with pytest.raises(ValueError, match="ID"):
        _run(model, tmp_path, executed, reviews, step=step)
    assert len(model.inputs) == 2 and model.bindings[0] == model.bindings[1]
    assert not executed and not reviews


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_mixed_submission_does_not_finish_or_replay(tmp_path, decision):
    action = _call("write", "write", path="a", content="text", purpose="report")
    model = Model(responses=[
        _reply(_submission("early", status="completed", result="premature"), action),
        _reply(_submission("final")),
    ])
    executed, reviews = [], []
    result = _run(model, tmp_path, executed, reviews, decision=decision)
    assert len(reviews) == 1 and len(executed) == int(decision == "approve")
    assert len(model.inputs) == 2 and result["structured_response"].result == "done"
    feedback = {m.tool_call_id: m for m in model.inputs[1] if isinstance(m, ToolMessage)}
    assert set(feedback) == {"early", "write"} and "未被采纳" in feedback["early"].content
    assert feedback["write"].status == ("success" if decision == "approve" else "error")


@pytest.mark.parametrize("mode", ["native", "tool", "switch"])
def test_only_resubmission_drops_business_tools_and_rechecks_budget(tmp_path, mode, monkeypatch):
    from human_chat.context import budget

    estimates = []
    count = budget.payload_tokens
    monkeypatch.setattr(budget, "payload_tokens", lambda p: estimates.append(p) or count(p))
    final = AIMessage(content=json.dumps({"status": "blocked", "result": "waiting"}))
    model = Model(responses=[AIMessage(content="invalid"),
                             _reply(_submission(status="blocked", result="waiting")) if mode == "tool" else final],
                  profile={"structured_output": mode == "native"}, native_next=mode == "switch")
    result = _run(model, tmp_path, [], [])
    assert len(model.inputs) == 2 and result["structured_response"].status == "blocked"
    assert "write" in model.bindings[0]
    assert model.bindings[1] == (["StepResultSubmission"] if mode == "tool" else [])
    assert "单独提交" in model.inputs[1][-1].content
    assert len(estimates) == 4 and not estimates[2]["tools"] and len(estimates[3]["tools"]) == 1


def test_normal_step_and_two_failed_submissions_record_only_one_attempt(tmp_path, monkeypatch):
    valid = Model(responses=[_reply(_submission())])
    assert _run(valid, tmp_path, [], [])["structured_response"].status == "completed"
    assert len(valid.inputs) == 1
    model = Model(responses=[_reply(_submission(result="missing status")), _reply(_submission(), _submission("two"))])
    agent, context = _agent(model, tmp_path, [], [])
    monkeypatch.setattr(executor, "create_agent", lambda **kwargs: agent)
    node = executor.build_step_node(model, Settings(), [ask_user], _registry([]), None, "zh")
    step = PlanStep(instruction="report", success_criteria="done", review_after=False)
    # Isolate the new executor before the production graph is switched.
    invoke = agent.invoke
    monkeypatch.setattr(agent, "invoke", lambda data, config: invoke(data, config, context=context))
    update = node(ChatState(question="test", remaining_steps=[step]), {})
    assert len(model.inputs) == 2 and update["remaining_steps"] == []
    [record] = update["step_history"]
    assert record.result.status == "failed" and "可能已经生效" in record.result.result


def test_duplicate_then_missing_submission_uses_same_correction(tmp_path):
    model = Model(responses=[_reply(_submission(), _submission()), AIMessage(content="no submission")])
    with pytest.raises(StepSubmissionError):
        _run(model, tmp_path, [], [])
    assert len(model.inputs) == 2 and model.inputs[0] == model.inputs[1]
