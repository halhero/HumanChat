"""FastAPI application factory and process lifespan management."""

from collections.abc import AsyncIterator
from asyncio import Lock
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from human_chat import __version__
from human_chat.application import open_human_chat_application
from human_chat.api.errors import install_exception_handlers
from human_chat.api.frontend import install_frontend
from human_chat.api.routes.health import router as health_router
from human_chat.api.routes.sessions import router as sessions_router
from human_chat.api.routes.turns import router as turns_router
from human_chat.api.routes.voice import router as voice_router
from human_chat.api.routes.assistant_voice import router as assistant_voice_router
from human_chat.api.routes.settings import router as settings_router
from human_chat.settings_editor import SettingsEditor
from human_chat.config import PROJECT_ROOT, Settings
from human_chat.conversation import ConversationService
from human_chat.logging_config import setup_logging


def create_api(settings: Settings | None = None, *, env_path: Path | None = None) -> FastAPI:
    editor = SettingsEditor(env_path or PROJECT_ROOT / ".env", settings)
    active_settings = editor.boot_settings

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        setup_logging()
        state = application.state
        state.settings_lock = Lock()
        state.human_chat_application = state.conversation_service = None
        state.active_preferences = None
        with ExitStack() as resources:
            def start(settings, character):
                with ExitStack() as opening:
                    human_chat = opening.enter_context(open_human_chat_application(settings, character=character))
                    conversations = ConversationService(human_chat)
                    resources.enter_context(opening.pop_all())
                state.settings = settings
                state.human_chat_application = human_chat
                state.conversation_service = conversations

            state.start = start
            try:
                yield
            finally:
                if state.conversation_service is not None:
                    await state.conversation_service.shutdown()
                state.human_chat_application = state.conversation_service = None

    application = FastAPI(
        title="HumanChat API",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.settings_editor = editor
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.api_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "X-Turn-ID"],
    )

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid4().hex
        request.state.request_id = request_id[:128]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    install_exception_handlers(application)
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(settings_router, prefix="/api/v1")
    application.include_router(assistant_voice_router, prefix="/api/v1")
    application.include_router(sessions_router, prefix="/api/v1")
    application.include_router(turns_router, prefix="/api/v1")
    application.include_router(voice_router, prefix="/api/v1")
    install_frontend(application, active_settings.frontend_dist_path)
    return application


app = create_api()
