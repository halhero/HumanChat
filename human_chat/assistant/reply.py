"""Apply the configured screen language even when the persona suggests another."""

from human_chat.character import Character


def screen_instruction(character: Character) -> str:
    return f"屏幕回复必须使用 {character.reply_language}，此设置优先于角色提示中的语言偏好。"


def persona_prompt(character: Character) -> str:
    return f"{character.system_prompt}\n{screen_instruction(character)}"
