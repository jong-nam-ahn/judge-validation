#!/usr/bin/env python3
"""
Claude judge on Microsoft Foundry (Anthropic Messages API).

Same `complete(messages, temperature, max_tokens) -> (content, usage)` interface as
`azure_openai_judge.AzureOpenAIResponsesJudge`, so the runners can use either. Configured in `.env`:

    ANTHROPIC_ENDPOINT=https://<resource>.services.ai.azure.com/anthropic
    # optional; without it the judge authenticates with Entra ID (DefaultAzureCredential,
    # e.g. after `az login`):
    ANTHROPIC_API_KEY=<key>

Differences from the OpenAI judge that this wraps:

- `reasoning_effort` low/medium/high maps to `output_config.effort` (thinking is adaptive, on by
  default). "none" turns thinking off, which each model spells differently:
      Haiku 5.5  -> thinking={"type": "disabled"}
      Sonnet 5.5 -> thinking={"type": "between_tools"}  ("disabled" is a 400 there)
      Opus 5.5   -> impossible; thinking cannot be turned off, so "none" raises.
  With "none" no effort is sent (model default; both defaults are <= high, as required).
  Thinking tokens count against `max_tokens`, so give it room (~16k).
- `temperature` is never sent: current Claude models reject sampling parameters.
- `verbosity` has no equivalent and is ignored.
- Structured output uses `output_config.format` with the same JSON schema.
- A `refusal` stop reason (safety classifier) returns empty text, which the caller records as an
  error. No fallback model is configured on purpose: a silent switch to another model would
  contaminate a model comparison.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

CLAUDE_EFFORTS = {"none", "low", "medium", "high"}


def is_claude_model(model: str) -> bool:
    return str(model).lower().startswith("claude")


def thinking_off_param(model: str) -> Dict[str, str]:
    """The `thinking` value that turns thinking off for this model (effort "none")."""
    m = str(model).lower()
    if "opus" in m:
        raise ValueError(
            f"{model}: thinking cannot be turned off on Opus 5.5, so reasoning_effort='none' "
            "is unavailable; use low/medium/high."
        )
    if "sonnet" in m:
        return {"type": "between_tools"}
    return {"type": "disabled"}


class AzureAnthropicJudge:
    """Chat-style judge backed by Claude on Microsoft Foundry."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
        verbosity: Optional[str] = None,  # accepted for interface parity; unused
        max_retries: int = 2,
        timeout: float = 300.0,
    ):
        """
        Args:
            model: Foundry deployment name (e.g. "claude-haiku-5-5").
            api_key: Defaults to ``ANTHROPIC_API_KEY``; if neither is set, Entra ID.
            base_url: Defaults to ``ANTHROPIC_ENDPOINT``; ends in ``/anthropic``.
            json_schema: Optional ``{"name", "schema", ...}``; only ``schema`` is used.
            reasoning_effort: none / low / medium / high ("none" = thinking off; see module
                docstring). Omitted when None: model default, which differs by model.
            max_retries: Transport-level retries (429 / 5xx / connection errors).
            timeout: Per-request timeout in seconds.
        """
        from anthropic import AnthropicFoundry  # lazy, so the module imports without creds

        if reasoning_effort is not None and reasoning_effort not in CLAUDE_EFFORTS:
            raise ValueError(
                f"reasoning_effort={reasoning_effort!r} is not valid for Claude; "
                f"use one of {sorted(CLAUDE_EFFORTS)}."
            )
        # Resolved now so an impossible combination (Opus + "none") fails before any call.
        self._thinking = thinking_off_param(model) if reasoning_effort == "none" else None

        resolved_url = base_url or os.getenv("ANTHROPIC_ENDPOINT")
        if not resolved_url:
            raise ValueError(
                "No endpoint: pass base_url or set ANTHROPIC_ENDPOINT (see .env)."
            )
        resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        client_kwargs: Dict[str, Any] = {
            "base_url": resolved_url,
            "max_retries": int(max_retries),
            "timeout": float(timeout),
        }
        if resolved_key:
            client_kwargs["api_key"] = resolved_key
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            client_kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
                DefaultAzureCredential(), "https://ai.azure.com/.default"
            )

        self._model = model
        self._client = AnthropicFoundry(**client_kwargs)
        self._json_schema = json_schema
        self._reasoning_effort = reasoning_effort

    @staticmethod
    def _split_messages(messages: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, str]]]:
        """System messages become the top-level `system`; everything else stays in `messages`."""
        system: List[str] = []
        rest: List[Dict[str, str]] = []
        for m in messages or []:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            if role == "system":
                system.append(content)
            else:
                rest.append({"role": role, "content": content})
        return "\n\n".join(system).strip(), rest

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,  # ignored: rejected by current Claude models
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Returns ``(text, usage)``. Raises on transport/API errors so the caller can record them;
        a truncated (`max_tokens`) or refused response returns whatever text arrived, usually
        empty, which triggers the caller's retry and then an error row.
        """
        system, input_messages = self._split_messages(messages)

        kwargs: Dict[str, Any] = {
            "model": self._model,
            "messages": input_messages,
            "max_tokens": int(max_tokens or 16000),
        }
        if system:
            kwargs["system"] = system
        output_config: Dict[str, Any] = {}
        if self._thinking:
            kwargs["thinking"] = self._thinking
        elif self._reasoning_effort:
            output_config["effort"] = self._reasoning_effort
        if self._json_schema:
            output_config["format"] = {
                "type": "json_schema",
                "schema": self._json_schema["schema"],
            }
        if output_config:
            kwargs["output_config"] = output_config

        response = self._client.messages.create(**kwargs)

        text = "".join(b.text for b in response.content if b.type == "text")
        if response.stop_reason == "max_tokens":
            print("  WARNING: hit max_tokens (thinking counts toward it); raise --max-tokens.")
        elif response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            print(f"  WARNING: model refused (category={category}); recorded as error.")
            text = ""

        usage = response.usage
        input_tokens = int(
            (usage.input_tokens or 0)
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0)
        )
        output_tokens = int(usage.output_tokens or 0)
        token_usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        return text, token_usage
