"""LLM client abstraction.

Reasoning agents (Planner, Synthesizer, Verifier) depend on the :class:`LLMClient`
interface rather than a concrete SDK, so they can be unit-tested with a scripted
fake and the provider can change without touching agent code. The default
implementation targets Anthropic Claude; the model name always comes from
:class:`~herald.config.Settings`, never hardcoded.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from herald.config import Settings
from herald.exceptions import AgentError


class LLMResponse(BaseModel):
    """A single completion with token accounting for the audit trail."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(ABC):
    """Generates completions from a system + user prompt pair."""

    @abstractmethod
    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        """Return a completion for the given prompts."""
        raise NotImplementedError


class AnthropicLLMClient(LLMClient):
    """LLM client backed by the Anthropic Messages API."""

    def __init__(self, settings: Settings, client: AsyncAnthropic | None = None) -> None:
        """Initialise the client.

        Args:
            settings: Supplies the API key.
            client: Injectable async Anthropic client (created if omitted).
        """
        self._client = client or AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value()
        )

    async def generate(self, system: str, user: str, *, model: str, max_tokens: int) -> LLMResponse:
        """Call the Messages API and extract the text content."""
        message = await self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from LLM output.

    Tolerates prose or Markdown fences around the JSON, which models sometimes
    add despite instructions.

    Args:
        text: Raw model output.

    Returns:
        The parsed JSON object.

    Raises:
        AgentError: If no valid JSON object can be extracted.
    """
    start = text.find("{")
    if start == -1:
        raise AgentError("no JSON object found in LLM output")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return _loads(text[start : index + 1])
    raise AgentError("unbalanced JSON object in LLM output")


def _loads(candidate: str) -> dict[str, Any]:
    """Parse a JSON object string, raising :class:`AgentError` on failure."""
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise AgentError(f"invalid JSON in LLM output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AgentError("expected a JSON object from the LLM")
    return parsed
