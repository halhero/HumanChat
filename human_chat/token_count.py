"""Token estimates used for bounded history and model inputs."""

import json
import math
from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def encoding():
    return tiktoken.get_encoding("cl100k_base")


def text_tokens(text):
    return math.ceil(len(encoding().encode(text)) * 1.25)


def payload_tokens(payload):
    return text_tokens(json.dumps(payload, ensure_ascii=False, default=str))
