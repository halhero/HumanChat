"""Select complete recent conversation turns within the caller's budget."""

from langchain_core.messages import HumanMessage

from human_chat.token_count import payload_tokens


def select_recent_turns(messages, budget, *, before_id: str | None = None):
    end = len(messages)
    if before_id is not None:
        for end in range(len(messages) - 1, -1, -1):
            if messages[end].id == before_id:
                break
        else:
            raise ValueError("Memory source is not present in its checkpoint history")

    selected = []
    index = end - 1
    while index >= 0:
        end = index + 1
        while index > 0 and not isinstance(messages[index], HumanMessage):
            index -= 1
        group = messages[index:end]
        trial = [*group, *selected]
        if payload_tokens([m.model_dump(mode="json") for m in trial]) > budget:
            break
        selected = trial
        index -= 1
    return selected
