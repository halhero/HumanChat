"""Plain permission task results cross the checkpoint boundary; plans stay local."""

from typing import TypedDict

from pydantic import TypeAdapter

from human_chat.tool_permissions import PermissionDenied, PermissionPolicy, PermissionRequest


class PreparedBuiltin(TypedDict):
    base: PermissionPolicy
    additional: PermissionRequest
    operation_confirmation: bool
    host_args: dict[str, str]


request_codec = TypeAdapter(PermissionRequest)


def prepared_builtin(base, evaluation, confirmation, host_args) -> PreparedBuiltin:
    if "error" in evaluation:
        raise PermissionDenied(evaluation["error"])
    return PreparedBuiltin(base=base, additional=request_codec.validate_python(evaluation["additional"]),
                           operation_confirmation=confirmation, host_args=host_args)
