"""Synthetic memory operations used across storage, retrieval and graph tests."""

from datetime import datetime, timedelta, timezone

from human_chat.memory.models import Assertion, Evidence, Mutation


def operation(name, *, second=0, kind="add", target=None, assertion=None, fields=()):
    return Mutation(
        id=name,
        user_id="default",
        kind=kind,
        text=name,
        assertion=assertion or Assertion(
            subject="HumanChat", relation="目标", value="记忆模块", state="进行中", deadline="年底"
        ),
        evidence=[Evidence(
            message_id=f"source-{name}",
            user_id="default",
            session_id="s1",
            message_time=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=second),
            quote=name,
        )],
        target_id=target.id if target else None,
        expected_version=target.version if target else None,
        fields=list(fields),
    )


def remember(service, text):
    """Seed synthetic memory through the same mutation boundary as the worker."""
    result = service.apply(operation(text, assertion=Assertion(
        subject="user:default", relation="背景", value=text,
    )))
    assert result.outcome == "applied"
    return service.get_item(result.item_id)
