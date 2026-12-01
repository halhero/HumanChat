from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class CharacterTtsConfig(BaseModel):
    """Voice profile sent to the configured GPT-SoVITS-compatible service."""

    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = "ja"
    text_lang: str = "ja"
    split_method: str = "cut5"
    speed_factor: float = Field(default=1.0, ge=0.25, le=4.0)

    @property
    def configured(self):
        return all(v.strip() for v in (self.ref_audio_path, self.prompt_text, self.prompt_lang, self.text_lang))


class Character(BaseModel):
    id: str
    avatar: str = ""
    auto_speak: bool = False
    name: str
    reply_language: str = "ja"
    system_prompt: str
    tts: CharacterTtsConfig | None = None


def load_character(path: Path) -> Character:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"Character config is empty: {path}")
    return Character(**data)
