"""FastAPI dependencies that expose application-scoped resources."""

from ipaddress import ip_address
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from human_chat.application import HumanChatApplication
from human_chat.api.errors import ApiError
from human_chat.conversation import ConversationService


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def require_local_request(connection: HTTPConnection):
    origin = connection.headers.get("origin")
    host = connection.headers.get("host", "")
    scheme = "https" if connection.url.scheme in {"https", "wss"} else "http"
    try:
        allowed = connection.client and _loopback(connection.client.host) and _loopback(connection.url.hostname)
        if origin is not None:
            allowed = (allowed and _loopback(urlsplit(origin).hostname) and
                       origin in (f"{scheme}://{host}", *connection.app.state.settings.api_cors_origins))
        elif connection.scope["type"] == "websocket":
            allowed = False
    except ValueError:
        allowed = False
    if not allowed:
        raise ApiError(403, "local_only", "This operation requires a trusted local request.")


def get_human_chat_application(request: Request) -> HumanChatApplication:
    application = getattr(request.app.state, "human_chat_application", None)
    if application is None:
        raise ApiError(503, "startup_required", "Confirm settings before starting HumanChat.")
    return application


HumanChatApplicationDependency = Annotated[
    HumanChatApplication,
    Depends(get_human_chat_application),
]


def get_conversation_service(request: Request) -> ConversationService:
    service = getattr(request.app.state, "conversation_service", None)
    if service is None:
        raise ApiError(503, "startup_required", "Confirm settings before starting HumanChat.")
    return service


ConversationServiceDependency = Annotated[
    ConversationService,
    Depends(get_conversation_service),
]
