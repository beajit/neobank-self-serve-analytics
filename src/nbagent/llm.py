"""Thin provider abstraction. Every backend implements `complete(system, user) -> str`.

Keeping the interface this small makes the agent provider-agnostic and lets the test suite use
a deterministic fake instead of a network call.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel, ValidationError


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int = 1500) -> None:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError("pip install 'nbagent[anthropic]'") from e
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class OpenAILLM:
    """OpenAI or Azure OpenAI chat completions with JSON mode."""

    def __init__(self, model: str, azure: bool = False) -> None:
        try:
            import openai
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'nbagent[openai]'") from e
        if azure:
            self.client = openai.AzureOpenAI(
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
        else:
            self.client = openai.OpenAI()
        self.model = model
        self.name = f"{'azure_openai' if azure else 'openai'}:{model}"

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


class FakeLLM:
    """Deterministic test double. `responder` maps the user prompt to a raw completion."""

    def __init__(self, responder: Callable[[str, str], str]) -> None:
        self.responder = responder
        self.calls: list[tuple[str, str]] = []
        self.name = "fake"

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.responder(system, user)


def build_llm(provider: str, model: str) -> LLM:
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "azure_openai":
        return OpenAILLM(model, azure=True)
    raise ValueError(f"Unknown provider '{provider}'. Use anthropic | openai | azure_openai.")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_model(raw: str, model: type[BaseModel]) -> BaseModel:
    """Parse an LLM completion into a Pydantic model, tolerating code fences and preamble."""
    text = raw.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("No JSON object found in model output")
        text = text[start : end + 1]
    try:
        return model.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Model output is not a valid {model.__name__}: {e}") from e
