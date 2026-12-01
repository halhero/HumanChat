"""Local-only CAM++ enrollment and the two calibrated speaker checks."""

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from human_chat.config import PROJECT_ROOT


class SpeakerUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Calibration:
    prefix_samples: int
    prefix_cosine: float
    final_cosine: float


# Personal trial with five owner recordings; other-speaker acceptance is unmeasured.
CALIBRATION: Calibration | None = Calibration(
    prefix_samples=19_200,  # 1.2 seconds of 16 kHz audio
    prefix_cosine=0.50,
    final_cosine=0.50,
)


class OwnerSpeaker:
    def __init__(self, directory: Path = PROJECT_ROOT / "data" / "speaker"):
        self.model = directory / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
        self.template = directory / "owner.npy"
        self._lock = Lock()
        self._extractor = None
        self.calibration = CALIBRATION

    def load(self):
        with self._lock:
            if self._extractor is None:
                if not self.model.is_file():
                    raise SpeakerUnavailable("未找到本机 CAM++ 声纹模型。")
                try:
                    import sherpa_onnx

                    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                        model=str(self.model), provider="cpu",
                    )
                    self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
                except Exception as exc:
                    raise SpeakerUnavailable("无法加载 CAM++，请检查模型文件和可选依赖。") from exc
            return self._extractor

    def embedding(self, pcm: bytes) -> np.ndarray:
        if not pcm or len(pcm) % 2:
            raise ValueError("需要 16 kHz 单声道 PCM16LE 录音。")
        samples = np.frombuffer(pcm, dtype="<i2")
        if not samples.any():
            raise ValueError("录音没有声音。")
        extractor = self.load()
        stream = extractor.create_stream()
        stream.accept_waveform(16000, samples.astype(np.float32) / 32768)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError("录音不足以提取声纹。")
        vector = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(vector)
        if vector.shape != (extractor.dim,) or not np.isfinite(norm) or not norm:
            raise ValueError("未取得有效声纹。")
        return vector / norm

    def enroll(self, pcm: bytes) -> None:
        if self.template.exists():
            raise FileExistsError
        vector = self.embedding(pcm)
        # Publish a complete template without replacing another tab's enrollment.
        with NamedTemporaryFile(dir=self.template.parent, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with path.open("wb") as out:
                np.save(out, vector, allow_pickle=False)
            os.link(path, self.template)
        finally:
            path.unlink(missing_ok=True)

    def verify(self, pcm: bytes, *, final: bool) -> bool:
        calibration = self.calibration
        if calibration is None:
            return False
        owner = np.load(self.template, allow_pickle=False)
        vector = self.embedding(pcm)
        score = float(np.dot(owner, vector))
        threshold = calibration.final_cosine if final else calibration.prefix_cosine
        logging.getLogger(__name__).info("Speaker %s: duration_ms=%.0f score=%.6f threshold=%.2f",
                                         "final" if final else "prefix", len(pcm) / 32, score, threshold)
        return bool(np.isfinite(score) and score >= threshold)
