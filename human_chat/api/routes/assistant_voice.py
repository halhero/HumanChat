"""Local owner enrollment and assistant-only realtime voice input."""

import asyncio
from importlib.util import find_spec

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from starlette.requests import HTTPConnection

from human_chat.api.errors import ApiError
from human_chat.api.dependencies import require_local_request
from human_chat.voice.realtime import ListenError, verified_text
from human_chat.voice.speaker import OwnerSpeaker, SpeakerUnavailable


router = APIRouter(prefix="/voice", tags=["voice"])


def _speaker(connection: HTTPConnection) -> OwnerSpeaker:
    state = connection.app.state
    if not hasattr(state, "owner_speaker"):
        state.owner_speaker = OwnerSpeaker()
    return state.owner_speaker


async def _check_realtime_voice_ready(connection, speaker):
    """Check the whole listening path; the first check may load the speaker model."""
    state = connection.app.state
    configured = (
        state.conversation_service is not None and speaker.calibration is not None
        and speaker.template.is_file() and speaker.model.is_file()
        and state.settings.stt_provider == "dashscope" and state.settings.stt_api_key.strip()
        and state.settings.stt_base_url.strip().rstrip("/") in (
            "", "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        and find_spec("websockets") and find_spec("sherpa_onnx")
    )
    if not configured:
        return False
    try:
        await asyncio.to_thread(speaker.load)
    except SpeakerUnavailable:
        return False
    return True


@router.get("/speaker/status")
async def status(request: Request):
    require_local_request(request)
    speaker = _speaker(request)
    return {"ready": await _check_realtime_voice_ready(request, speaker), "enrolled": speaker.template.is_file()}


async def _pcm(request: Request):
    audio = bytearray()
    async for frame in request.stream():
        if len(audio) + len(frame) > request.app.state.settings.stt_max_audio_bytes:
            raise ApiError(413, "audio_too_large", "录音超过大小限制。")
        audio.extend(frame)
    if audio and request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        raise ApiError(415, "pcm_required", "请发送原始 PCM16LE 录音。")
    return bytes(audio)


async def _speaker_operation(request, *, enroll):
    require_local_request(request)
    speaker = _speaker(request)
    pcm = await _pcm(request)
    try:
        if enroll:
            await asyncio.to_thread(speaker.enroll, pcm)
        elif pcm:
            await asyncio.to_thread(speaker.embedding, pcm)
        else:
            await asyncio.to_thread(speaker.load)
    except FileExistsError as exc:
        raise ApiError(409, "already_enrolled", "主人声纹已录入，不支持替换。") from exc
    except ValueError as exc:
        raise ApiError(422, "invalid_audio", "录音不足以提取有效声纹。") from exc
    except SpeakerUnavailable as exc:
        raise ApiError(503, "speaker_unavailable", str(exc)) from exc
    return {"ok": True}


@router.post("/speaker/test")
async def test_model(request: Request):
    return await _speaker_operation(request, enroll=False)


@router.post("/speaker/enroll")
async def enroll_owner(request: Request):
    return await _speaker_operation(request, enroll=True)


@router.websocket("/listen")
async def listen(ws: WebSocket):
    try:
        require_local_request(ws)
    except ApiError:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        query = ws.query_params
        review = bool(query)
        if review and (len(query.multi_items()) != 2 or not query.get("turn_id")
                       or not query.get("item_id")):
            raise ListenError("审核项标识无效。")
        speaker = _speaker(ws)
        state = ws.app.state
        if not await _check_realtime_voice_ready(ws, speaker):
            raise ListenError("实时语音尚未就绪，请检查启动配置、声纹录入与校准。")

        async def frames():
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(message["code"])
                if message.get("text") == "finish":
                    return
                if message.get("bytes") is None:
                    raise ListenError("需要录音数据或结束标记。")
                yield message["bytes"]

        async def partial(text):
            await ws.send_json({"type": "partial", "text": text})

        settings = state.settings
        text = await asyncio.wait_for(verified_text(
            speaker, frames(), settings.stt_max_audio_bytes, settings.stt_api_key, partial,
        ), timeout=settings.stt_timeout_seconds)
        if review:
            decision = await state.conversation_service.classify_review_speech(
                query["turn_id"], query["item_id"], text,
            )
            if decision not in ("approve", "reject"):
                raise ListenError("未取得有效的审核结果。")
            await ws.send_json({"type": "decision", "text": decision})
        else:
            await ws.send_json({"type": "final", "text": text})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        # Provider exceptions can include private audio, text or credentials.
        message = str(exc) if isinstance(exc, ListenError) else "本轮语音处理失败，请重试或打字。"
        await ws.send_json({"type": "error", "text": message})
    await ws.close()
