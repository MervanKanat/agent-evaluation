"""Provider-agnostic model interface used by LLM judges and simulated users.

Implement `Model` for any provider (OpenAI, Gemini, a LiteLLM gateway, a local
model). `AnthropicModel` is the default.
"""
from __future__ import annotations

import json
import os
from typing import Any, Protocol

from .core import Usage

# USD per 1M tokens (input, output). Used for cost tracking only; update as prices change.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

DEFAULT_MODEL = os.environ.get("AGENT_EVAL_MODEL", "claude-opus-5-5")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * inp + output_tokens * out) / 1_000_000


class Model(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict[str, str]]) -> tuple[str, Usage]:
        """Plain text completion over [{"role": "user"|"assistant", "content": str}]."""
        ...

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> tuple[dict[str, Any], Usage]:
        """Completion constrained to a JSON schema."""
        ...


class ModelRefusal(RuntimeError):
    pass


class AnthropicModel:
    """Claude via the official SDK (`pip install anthropic`).

    Credentials: `ant auth login` or ANTHROPIC_API_KEY.
    Server-side refusal fallbacks are on by default (beta); pass fallbacks=False to disable.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", max_tokens: int = 16000, fallbacks: bool = True, client: Any = None):
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, **params: Any) -> Any:
        params.setdefault("output_config", {})["effort"] = self.effort
        if self.fallbacks:
            return self.client.beta.messages.create(
                model=self.name,
                max_tokens=self.max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **params,
            )
        return self.client.messages.create(model=self.name, max_tokens=self.max_tokens, **params)

    def _finish(self, response: Any) -> tuple[str, Usage]:
        if response.stop_reason == "refusal":
            raise ModelRefusal(f"{self.name} declined the request")
        text = "".join(b.text for b in response.content if b.type == "text")
        u = response.usage
        served_by = getattr(response, "model", self.name)
        return text, Usage(u.input_tokens, u.output_tokens, cost_usd(served_by, u.input_tokens, u.output_tokens))

    def complete(self, system: str, messages: list[dict[str, str]]) -> tuple[str, Usage]:
        return self._finish(self._create(system=system, messages=messages))

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> tuple[dict[str, Any], Usage]:
        response = self._create(
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text, usage = self._finish(response)
        return json.loads(text), usage
