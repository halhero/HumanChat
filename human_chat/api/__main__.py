"""Run the HumanChat API with ``python -m human_chat.api``."""

import uvicorn

from human_chat.api.app import app


class HumanChatServer(uvicorn.Server):
    async def shutdown(self, sockets=None):
        # Uvicorn waits for active SSE connections before the ASGI lifespan hook.
        service = self.config.app.state.conversation_service
        if service is not None:
            service.begin_shutdown()
        await super().shutdown(sockets)


def main() -> None:
    settings = app.state.settings
    HumanChatServer(uvicorn.Config(app, host=settings.api_host, port=settings.api_port)).run()


if __name__ == "__main__":
    main()
