"""LLM factory and structured-output retry/fallback helpers."""

import os
from typing import TypeVar

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"


def _resolve_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment.")
    return api_key


def get_chat_model(model_name: str | None = None) -> BaseChatModel:
    """Build a chat model from .env configuration without logging secrets."""
    provider = os.getenv("LLM_PROVIDER", "google_genai").strip().lower()
    chosen_model = (model_name or os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()

    if provider in ("google_genai", "gemini", "google"):
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=_resolve_api_key(),
            max_retries=2,
            timeout=30.0,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Supported: google_genai."
    )


def invoke_structured_with_fallback(
    messages: list[BaseMessage],
    schema_cls: type[T],
) -> tuple[T, str | None]:
    """Invoke structured output with one primary retry, then fallback model.

    Returns (parsed_model, note_or_none).
    """
    primary_name = os.getenv("LLM_MODEL", DEFAULT_MODEL).strip()
    fallback_name = os.getenv("FALLBACK_LLM_MODEL", DEFAULT_FALLBACK_MODEL).strip()

    attempts: list[tuple[str, str]] = [
        (primary_name, "primary attempt 1"),
        (primary_name, "primary retry"),
        (fallback_name, "fallback model"),
    ]
    last_error: Exception | None = None

    for model_name, stage in attempts:
        try:
            llm = get_chat_model(model_name=model_name)
            structured = llm.with_structured_output(schema_cls)
            result = structured.invoke(messages)
            if isinstance(result, schema_cls):
                note = None if stage == "primary attempt 1" else f"Structured output succeeded on {stage} ({model_name})."
                return result, note
            last_error = TypeError(f"Unexpected structured return type: {type(result)}")
        except Exception as exc:  # noqa: BLE001 - catch API/validation errors cleanly for retry
            last_error = exc

    raise RuntimeError(
        f"Structured output for {schema_cls.__name__} failed after retry and fallback: {type(last_error).__name__}"
    ) from last_error
