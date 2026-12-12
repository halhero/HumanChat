from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from human_chat.config import Settings


def create_embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.memory_embedding_model,
        base_url=settings.effective_embedding_base_url,
        api_key=settings.memory_embedding_api_key or settings.openai_api_key,
        check_embedding_ctx_length=False,
        chunk_size=10,
        max_retries=1,
        request_timeout=settings.llm_timeout_seconds,
        model_kwargs={"encoding_format": "float"},
    )


def non_reasoning_options(settings: Settings) -> dict:
    """Only override thinking for models that support the Qwen request parameter."""
    if settings.llm_model.startswith("qwen"):
        return {"extra_body": {"enable_thinking": False}}
    return {}


def create_chat_model(settings: Settings, *, for_memory: bool = False) -> ChatOpenAI:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured. Please set it in .env.")

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
        max_tokens=settings.memory_output_tokens if for_memory else settings.chat_output_tokens,
        # Current Qwen memory calls need usable JSON, not an output window spent on reasoning.
        **(non_reasoning_options(settings) if for_memory else {}),
    )

