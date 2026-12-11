"""LLM provider factory and resilient structured-output caller with repair retries."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from config.settings import get_settings

T = TypeVar("T", bound=BaseModel)
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8")


def create_chat_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
) -> Any:
    """Instantiate a LangChain chat model for Gemini or Ollama."""
    settings = get_settings()
    prov = (provider or settings.llm_provider).strip().lower()

    if prov == "gemini":
        key = (api_key or settings.gemini_api_key).strip()
        if not key:
            raise ValueError("Gemini API key is required when provider is 'gemini'.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or settings.gemini_model,
            google_api_key=key,
            temperature=temperature,
        )

    if prov == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name or settings.ollama_model,
            base_url=base_url or settings.ollama_base_url,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {prov}")


def _extract_json_block(text: str) -> str:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence:
        return fence.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _extract_tokens(response: Any) -> int:
    if response is None:
        return 0
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total is not None:
            return int(total)
        return int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage_metadata") or {}
        if isinstance(tok_usage, dict):
            return int(tok_usage.get("total_tokens", 0))
    return 0


def invoke_structured_with_repair(
    llm: Any,
    schema: Type[T],
    system_prompt: str,
    user_prompt: str,
    max_repairs: int = 2,
) -> Tuple[T, int, int]:
    """Invoke LLM with Pydantic validation and bounded JSON repair retries.

    Returns (parsed_model, llm_requests, total_tokens).
    """
    requests_made = 0
    tokens_total = 0
    last_error = ""
    raw_text = ""

    # Attempt 1: prefer native structured output if supported
    try:
        requests_made += 1
        if hasattr(llm, "with_structured_output"):
            try:
                structured = llm.with_structured_output(schema, include_raw=True)
                res = structured.invoke(
                    [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
                )
                if isinstance(res, dict) and res.get("parsed") is not None:
                    tokens_total += _extract_tokens(res.get("raw"))
                    return res["parsed"], requests_made, tokens_total
                if isinstance(res, schema):
                    return res, requests_made, tokens_total
                if isinstance(res, dict) and res.get("raw") is not None:
                    raw_msg = res["raw"]
                    tokens_total += _extract_tokens(raw_msg)
                    raw_text = getattr(raw_msg, "content", str(raw_msg))
                    last_error = str(res.get("parsing_error") or "Structured output parsing returned None")
            except (NotImplementedError, TypeError, AttributeError):
                # Fallback to standard invoke
                msg = llm.invoke(
                    [
                        SystemMessage(content=system_prompt + "\nRespond with valid JSON ONLY."),
                        HumanMessage(content=user_prompt),
                    ]
                )
                tokens_total += _extract_tokens(msg)
                raw_text = getattr(msg, "content", str(msg))
        else:
            msg = llm.invoke(
                [
                    SystemMessage(content=system_prompt + "\nRespond with valid JSON ONLY."),
                    HumanMessage(content=user_prompt),
                ]
            )
            tokens_total += _extract_tokens(msg)
            raw_text = getattr(msg, "content", str(msg))

        if raw_text:
            candidate_json = _extract_json_block(raw_text)
            parsed = schema.model_validate_json(candidate_json)
            return parsed, requests_made, tokens_total
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        last_error = str(exc)

    # Repair retries with validation feedback
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    for attempt in range(max_repairs):
        requests_made += 1
        repair_prompt = (
            f"Your previous output failed Pydantic schema validation.\n"
            f"Validation error:\n{last_error}\n\n"
            f"Previous raw output:\n{raw_text}\n\n"
            f"Target JSON Schema:\n{schema_json}\n\n"
            f"Return ONLY corrected valid JSON matching the schema."
        )
        msg = llm.invoke(
            [
                SystemMessage(content=system_prompt + "\nReturn ONLY valid JSON matching the requested schema."),
                HumanMessage(content=repair_prompt),
            ]
        )
        tokens_total += _extract_tokens(msg)
        raw_text = getattr(msg, "content", str(msg))
        try:
            candidate_json = _extract_json_block(raw_text)
            parsed = schema.model_validate_json(candidate_json)
            return parsed, requests_made, tokens_total
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)

    raise ValueError(
        f"Structured output validation failed after {1 + max_repairs} attempts: {last_error}"
    )
