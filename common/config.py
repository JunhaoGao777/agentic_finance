"""Shared LLM config. Both LangGraph and AutoGen read from here.

Kimi (Moonshot) speaks the OpenAI wire format, so we point the standard
OpenAI clients at Kimi's base_url. Switching providers later = change .env only.
"""
import os

from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.moonshot.ai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "moonshot-v1-32k")


def _require_key() -> None:
    if not LLM_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY is empty. Copy .env.example to .env and paste your Kimi key."
        )


def get_langchain_llm(temperature: float = 0.0):
    """OpenAI-compatible chat model for LangGraph / LangChain code."""
    from langchain_openai import ChatOpenAI

    _require_key()
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=temperature,
    )


def get_autogen_client():
    """OpenAI-compatible model client for AutoGen (autogen 0.4+).

    AutoGen can't infer the capabilities of a non-OpenAI model name, so we
    declare them with model_info (a plain dict — it's a TypedDict).
    """
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    _require_key()
    return OpenAIChatCompletionClient(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
    )
