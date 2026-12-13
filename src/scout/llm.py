"""Model factory. Every node gets its model here."""

import os

from langchain_google_genai import ChatGoogleGenerativeAI


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. "
            "Copy .env.example to .env and fill it in."
        )

    return ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite"),
        temperature=temperature,
        max_retries=2,
        timeout=60,
    )