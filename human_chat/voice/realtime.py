"""One bounded utterance per Bailian duplex task; never promote partial text."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from uuid import uuid4

from human_chat.voice.speaker import OwnerSpeaker
import numpy as np


logger = logging.getLogger(__name__)


class ListenError(RuntimeError):
    """A safe-to-display failure of this utterance."""


async def transcribe(
    key: str, frames: AsyncIterator[bytes], partial: Callable[[str], Awaitable[None]],
) -> str:
    from websockets.asyncio.client import connect

    task_id = str(uuid4())

    def command(action, payload):
        return json.dumps({
            "header": {"action": action, "task_id": task_id, "streaming": "duplex"},
            "payload": {"input": {}, **payload},
        })

    async with connect(
        "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
        additional_headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        async def receive():
            packet = json.loads(await ws.recv())
            header = packet["header"]
            if header["task_id"] != task_id:
                raise ListenError("语音识别轮次不匹配。")
            return header["event"], packet

        await ws.send(command("run-task", {
            "task_group": "audio", "task": "asr", "function": "recognition",
            "model": "paraformer-realtime-v2",
            "parameters": {"format": "pcm", "sample_rate": 16000},
        }))
        if (await receive())[0] != "task-started":
            raise ListenError("百炼未启动实时识别。")

        finishing = False

        async def upload():
            nonlocal finishing
            async for frame in frames:
                await ws.send(frame)
            finishing = True
            await ws.send(command("finish-task", {}))

        async def results():
            complete = []
            pending = None
            while True:
                event, packet = await receive()
                if event == "task-finished":
                    text = "".join(complete).strip()
                    if not finishing or pending is not None or not text:
                        raise ListenError("未收到完整的最终转写。")
                    return text
                if event != "result-generated":
                    raise ListenError("百炼实时识别失败。")
                sentence = packet["payload"]["output"]["sentence"]
                if sentence.get("heartbeat"):
                    continue
                pending = sentence["text"]
                if sentence["sentence_end"] is True:
                    complete.append(pending)
                    pending = None
                await partial("".join(complete) + (pending or ""))

        sender = asyncio.create_task(upload())
        reader = asyncio.create_task(results())
        try:
            _, text = await asyncio.gather(sender, reader)
            return text
        finally:
            sender.cancel()
            reader.cancel()
            await asyncio.gather(sender, reader, return_exceptions=True)


async def verified_text(
    speaker: OwnerSpeaker, frames: AsyncIterator[bytes], limit: int, key: str,
    partial: Callable[[str], Awaitable[None]],
) -> str:
    calibration = speaker.calibration
    if calibration is None:
        raise ListenError("声纹尚未校准。")
    audio = bytearray()
    prefix_bytes = calibration.prefix_samples * 2

    async def bounded():
        async for frame in frames:
            if not frame or len(frame) % 2 or len(audio) + len(frame) > limit:
                raise ListenError("录音格式或长度不正确。")
            audio.extend(frame)
            yield frame

    checked = bounded()
    # Network chunks need not align with 20 ms PCM frames. Scan each frame once.
    frame_bytes = 640
    cursor = streak = 0
    onset = None
    async for _ in checked:
        while onset is None and cursor + frame_bytes <= len(audio):
            samples = np.frombuffer(audio, dtype="<i2", count=320, offset=cursor).astype(np.float32)
            streak = streak + 1 if np.mean(samples * samples) > (0.012 * 32768) ** 2 else 0
            cursor += frame_bytes
            if streak == 3:
                onset = cursor - streak * frame_bytes
        if onset is not None and len(audio) - onset >= prefix_bytes:
            break
    available = len(audio) - onset if onset is not None else 0
    if available < prefix_bytes:
        logger.info("Speaker prefix: captured_ms=%.0f from_onset_ms=%.0f score=not_computed threshold=%.2f",
                    len(audio) / 32, available / 32, calibration.prefix_cosine)
        if onset is None:
            raise ListenError("没有检测到持续发声，本轮未转写。")
        raise ListenError(f"开头音频不足 {prefix_bytes / 32000:g} 秒，尚未比对声纹。")
    if not await asyncio.to_thread(
        speaker.verify, bytes(audio[onset:onset + prefix_bytes]), final=False,
    ):
        raise ListenError("未通过开头声纹验证。")

    async def authorized():
        yield bytes(audio)
        async for frame in checked:
            yield frame

    text = await transcribe(key, authorized(), partial)
    if not await asyncio.to_thread(speaker.verify, bytes(audio), final=True):
        raise ListenError("未通过整句声纹验证。")
    return text
