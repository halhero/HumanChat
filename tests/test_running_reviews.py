"""Exercise the running-turn protocol before routing production tools to it."""

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from langgraph.errors import GraphDrained

from human_chat.api.__main__ import HumanChatServer
from human_chat.api.errors import install_exception_handlers
from human_chat.api.routes.turns import router
from human_chat.api.sse import _encode_event
from human_chat.conversation.interactions import ApprovalRequest, UserInputRequest, UserInputResult
from human_chat.conversation.models import ConversationEvent, ReviewNotPending, SessionBusyError, TurnStatus
from human_chat.conversation.service import ConversationService


@asynccontextmanager
async def _running_service():
    discarded = []
    service = ConversationService(SimpleNamespace(
        get_session=lambda key: SimpleNamespace(id=key.strip()), recover_session_review=lambda session: None,
        discard_pending_turn=discarded.append,
    ))
    finish = Event()

    def run(turn, queue, loop, *_):
        finish.wait()
        loop.call_soon_threadsafe(queue.put_nowait, ConversationEvent("turn.progress", {"turn_id": turn.id}))

    service._execute_phase = run
    api = FastAPI()
    api.state.conversation_service = service
    api.include_router(router)
    install_exception_handlers(api)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://localhost") as client:
        try:
            yield service, client, finish
        finally:
            finish.set()
            await service.shutdown()


async def _open(service, session):
    stream = await service.start_turn(session, "test")
    events = service.iter_events(stream)
    assert (await anext(events)).type == "turn.started"
    turn = service._turns[stream.turn_id]
    return turn, events


async def _snapshot(events):
    event = await anext(events)
    assert event.type == "review.updated"
    return event.data


def _url(turn, item):
    return f"/turns/{turn.id}/reviews/{item['item_id']}/decision"


@pytest.mark.parametrize("disconnect", [False, True])
def test_uvicorn_unblocks_live_review_stream(disconnect):
    async def scenario():
        discarded = []
        service = ConversationService(SimpleNamespace(
            get_session=lambda key: SimpleNamespace(id=key), recover_session_review=lambda session: None,
            discard_pending_turn=discarded.append,
        ))

        def wait_for_approval(turn, *_):
            turn.interactions.request_approval(ApprovalRequest("one", "Review", ()))
            pytest.fail("stopping is not a decision")

        service._execute_phase = wait_for_approval
        api = FastAPI()
        api.state.conversation_service = service
        api.include_router(router)
        server = HumanChatServer(uvicorn.Config(api, host="127.0.0.1", port=0, log_level="error", ws="none"))
        running = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(6):
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                    async with client.stream("POST", "/sessions/example/turns", json={"message": "test"}) as response:
                        lines = response.aiter_lines()
                        async for line in lines:
                            if line == "event: review.updated":
                                break
                        turn = service._turns[response.headers["X-Turn-ID"]]
                        assert turn.status == TurnStatus.RUNNING
                        if not disconnect:
                            server.should_exit = True
                            assert "event: turn.cancelled" in [line async for line in lines]
                    await asyncio.shield(turn.task)
                    assert turn.status == TurnStatus.CANCELLED and discarded == ["example"]
        finally:
            server.should_exit = True
            service.begin_shutdown()
            await running
    asyncio.run(scenario())


@pytest.mark.parametrize("cause", ["cancel", "disconnect", "shutdown", "workspace", "workspace_shutdown"])
def test_stop_closes_waiters_before_running_work_releases_session(cause):
    async def scenario():
        async with _running_service() as (service, client, finish):
            turn, events = await _open(service, "one")
            waiting = turn.interactions
            b = asyncio.create_task(asyncio.to_thread(waiting.request_approval, ApprovalRequest("b", "B", ())))
            [pending] = (await _snapshot(events))["items"]
            c = asyncio.create_task(asyncio.to_thread(waiting.request_user_input, UserInputRequest("c", "C")))
            assert len((await _snapshot(events))["items"]) == 2
            d = asyncio.create_task(asyncio.to_thread(waiting.request_approval, ApprovalRequest("d", "D", ())))
            item = (await _snapshot(events))["items"][-1]
            assert (await client.post(_url(turn, item), json={"decision": "approve"})).status_code == 200
            assert await d == "approve"
            assert len((await _snapshot(events))["items"]) == 2
            if cause == "shutdown":
                service.begin_shutdown()
                service.begin_shutdown()
                with pytest.raises(SessionBusyError):
                    await service.start_turn("other", "new")
            elif cause == "disconnect":
                await service.disconnect(turn.id)
            elif cause == "cancel":
                await service.cancel_turn(turn.id)
            elif cause == "workspace_shutdown":
                # Queue the directory failure, then start shutdown before the loop handles it.
                with pytest.raises(GraphDrained):
                    waiting.check_start(approved=True)
                service.begin_shutdown()
            else:
                with pytest.raises(GraphDrained):
                    await asyncio.to_thread(waiting.check_start, approved=True)
            for waiter in (b, c):
                with pytest.raises(GraphDrained):
                    await asyncio.wait_for(waiter, 2)
            with pytest.raises(GraphDrained):
                waiting.check_start(approved=True)
            with pytest.raises(ReviewNotPending):
                service.submit_review(turn.id, pending["item_id"], {"decision": "approve"})
            assert turn.status == TurnStatus.CANCELLING and turn.control.drain_requested
            assert not turn.task.done() and (await service.get_session_turn("one")).id == turn.id
            finish.set()
            remaining = [event async for event in events]
            if cause.startswith("workspace"):
                assert remaining[-1].type == "turn.failed"
                assert set(remaining[-1].data) == {"turn_id", "message"}
                assert "工作目录" in remaining[-1].data["message"]
            else:
                assert remaining[-1].type == "turn.cancelled"
            assert await service.get_session_turn("one") is None
    asyncio.run(scenario())


def test_session_alias_cannot_open_a_second_running_turn():
    async def scenario():
        async with _running_service() as (service, _, _finish):
            turn, _events = await _open(service, " one ")
            assert (await service.get_session_turn("one")).id == turn.id
            with pytest.raises(SessionBusyError):
                await service.start_turn("one", "duplicate")
    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["cancel_turn", "disconnect"])
def test_stop_precedes_late_approval_while_another_session_recovers(stop):
    async def scenario():
        async with _running_service() as (service, _, _finish):
            turn, events = await _open(service, "one")
            waiting = asyncio.create_task(asyncio.to_thread(
                turn.interactions.request_approval, ApprovalRequest("a", "A", ())))
            item, = (await _snapshot(events))["items"]
            async with service._lock:
                stopping = asyncio.create_task(getattr(service, stop)(turn.id))
                await asyncio.sleep(0)
                with pytest.raises(ReviewNotPending):
                    service.submit_review(turn.id, item["item_id"], {"decision": "approve"})
            await stopping
            with pytest.raises(GraphDrained):
                await waiting
    asyncio.run(scenario())


def test_independent_deadlines_and_original_stream(monkeypatch):
    async def scenario():
        async with _running_service() as (service, client, finish):
            turn, events = await _open(service, "one")
            loop = asyncio.get_running_loop()
            now = loop.time()
            monkeypatch.setattr(loop, "time", lambda: now)
            request = turn.interactions.request_approval
            args = {"headers": {"Authorization": "synthetic-secret"}, "path": "demo"}
            a = asyncio.create_task(asyncio.to_thread(request, ApprovalRequest("a", "A", (("参数", args),))))
            first = await _snapshot(events)
            [item_a] = first["items"]
            encoded = _encode_event("review.updated", first)
            assert "synthetic-secret" not in encoded and "[REDACTED]" in encoded and "demo" in encoded
            assert args["headers"]["Authorization"] == "synthetic-secret"
            now += 60
            b = asyncio.create_task(asyncio.to_thread(request, ApprovalRequest("b", "B", ())))
            both = await _snapshot(events)
            assert both["items"][0] == item_a and both["turn_id"] == turn.id
            item_b = both["items"][1]
            response = await client.post(_url(turn, item_b), json={"decision": "approve"})
            assert response.status_code == 200 and response.json() == {"decision_accepted": True}
            assert (await _snapshot(events))["items"] == [item_a]
            assert await b == "approve" and not a.done() and turn.status == TurnStatus.RUNNING
            now += 240
            assert await _snapshot(events) == {"turn_id": turn.id, "items": [], "expired_item_id": item_a["item_id"]}
            assert await a == "timeout"
            # Same model ID and details, different item. The old POST cannot release it.
            again = asyncio.create_task(asyncio.to_thread(request, ApprovalRequest("b", "B", ())))
            [new_b] = (await _snapshot(events))["items"]
            assert new_b["item_id"] not in {"b", item_b["item_id"]}
            old = await client.post(_url(turn, item_b), json={"decision": "approve"})
            assert old.status_code == 404 and old.json()["error"]["code"] == "review_not_pending"
            now += 300  # POST at the deadline before the scheduled callback runs.
            late = await client.post(_url(turn, new_b), json={"decision": "approve"})
            assert late.status_code == 404 and late.json()["error"]["code"] == "review_not_pending"
            assert (await _snapshot(events))["expired_item_id"] == new_b["item_id"]
            assert await again == "timeout"
            finish.set()
            assert [event.type async for event in events] == ["turn.progress", "turn.completed"]

    asyncio.run(scenario())


def test_mixed_reviews_stay_with_original_question_and_session():
    async def scenario():
        async with _running_service() as (service, client, _):
            turn, events = await _open(service, "one")
            other, more = await _open(service, "two")
            a = asyncio.create_task(asyncio.to_thread(turn.interactions.request_approval, ApprovalRequest("a", "A", ())))
            [tool] = (await _snapshot(events))["items"]
            question = UserInputRequest("b", "保存到哪里？")
            b = asyncio.create_task(asyncio.to_thread(turn.interactions.request_user_input, question))
            [original, ask] = (await _snapshot(events))["items"]
            assert original == tool and ask["kind"] == "user_input" and ask["question"] == question.question
            c = asyncio.create_task(asyncio.to_thread(other.interactions.request_user_input, question))
            [elsewhere] = (await _snapshot(more))["items"]
            for item, payload in [
                (tool, {"decision": "respond", "message": "回答"}),
                (tool, {"decision": "approve", "message": "extra"}),
                (ask, {"decision": "approve"}),
                (ask, {"decision": "stop"}),
                (ask, {"decision": "respond", "message": "  "}),
            ]:
                response = await client.post(_url(turn, item), json=payload)
                assert response.status_code == 400 and response.json()["error"]["code"] == "invalid_review_decision"
            assert "请填写回答" in response.json()["error"]["message"]
            wrong = await client.post(_url(other, ask), json={"decision": "decline"})
            assert wrong.status_code == 404 and wrong.json()["error"]["code"] == "review_not_pending"
            assert not any(job.done() for job in (a, b, c))
            await client.post(_url(turn, ask), json={"decision": "decline"})
            assert (await _snapshot(events))["items"] == [tool]
            assert await b == UserInputResult("decline") and not c.done()
            await client.post(_url(other, elsewhere), json={"decision": "respond", "message": "  桌面 "})
            assert (await _snapshot(more))["items"] == []
            assert await c == UserInputResult("respond", "  桌面 ") and not a.done()
            await client.post(_url(turn, tool), json={"decision": "reject"})
            assert (await _snapshot(events))["items"] == [] and await a == "reject"

    asyncio.run(scenario())


def test_registration_and_timer_failure_release_the_tool_thread(monkeypatch):
    def fail(*args):
        raise OSError("unavailable")

    async def scenario():
        async with _running_service() as (service, _, _finish):
            turn, events = await _open(service, "one")
            reviews = turn.interactions
            request = ApprovalRequest("call", "A", ())
            with monkeypatch.context() as patch:
                patch.setattr("human_chat.conversation.interactions.uuid4", fail)
                waiting = Future()
                reviews._register(request, waiting)
                with pytest.raises(OSError, match="unavailable"):
                    waiting.result(timeout=0)

            task = asyncio.create_task(asyncio.to_thread(reviews.request_approval, request))
            [item] = (await _snapshot(events))["items"]
            with monkeypatch.context() as patch:
                patch.setattr(asyncio.get_running_loop(), "call_at", fail)
                reviews._settle(item["item_id"])  # Timer woke early and cannot reschedule.
            assert (await _snapshot(events))["items"] == []
            with pytest.raises(OSError, match="unavailable"):
                await task

    asyncio.run(scenario())
