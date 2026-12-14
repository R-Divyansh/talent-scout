"""Model factory plus a retry/fallback wrapper for structured output."""

import os
from typing import Callable

from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm(
    temperature: float = 0.0,
    fallback: bool = False
) -> ChatGoogleGenerativeAI:

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. "
            "Copy .env.example to .env and fill it in."
        )

    primary = os.getenv("GOOGLE_MODEL") or "gemini-3.5-flash-lite"

    if fallback:
        name = os.getenv("GOOGLE_FALLBACK_MODEL") or primary
    else:
        name = primary

    return ChatGoogleGenerativeAI(
        model=name,
        max_retries=2,
        timeout=120,
    )


def invoke_structured(
    schema,
    prompt: str,
    validate: Callable | None = None,
    attempts_per_model: int = 2
):
    notes: list[str] = []

    for label, use_fallback in (
        ("primary", False),
        ("fallback", True)
    ):
        for attempt in range(1, attempts_per_model + 1):
            try:
                model = get_llm(fallback=use_fallback)

                result = model.with_structured_output(
                    schema
                ).invoke(prompt)

                if result is None:
                    raise ValueError(
                        "Model output could not be parsed"
                    )

                if validate:
                    validate(result)

                return result, notes

            except Exception as exc:
                detail = (
                    f": {str(exc)[:120]}"
                    if isinstance(exc, ValueError)
                    else ""
                )

                notes.append(
                    f"LLM {label} model, attempt {attempt} "
                    f"failed ({type(exc).__name__}{detail})"
                )

    return None, notes