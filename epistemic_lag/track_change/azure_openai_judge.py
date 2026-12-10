#!/usr/bin/env python3
"""
Azure OpenAI judge (Responses API).

Implements the `complete(messages, temperature, max_tokens) -> (content, usage)` interface the
analyzers in this project expect, on top of the Azure endpoint configured in `.env`:

    OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com/openai/v1
    OPENAI_API_KEY=<key>

Deployment-specific behaviour this wraps (verified against `gpt-5.6-sol-2`):

- `temperature` is **rejected** with a 400 by reasoning deployments. It is sent only until the
  endpoint refuses it once, after which it is dropped for the life of the judge.
- Responses output may contain a `reasoning` item before the `message`, so the text is read
  from ``response.output_text`` rather than ``output[0]``.
- Strict `json_schema` structured output is supported, and is the default here: the judge is
  handed `fact_comparison_json_schema` so the model cannot return unparseable output.
- `usage` exposes `input_tokens` / `output_tokens` / `total_tokens` directly.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple


class AzureOpenAIResponsesJudge:
    """Chat-style judge backed by the Azure OpenAI Responses API."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[str] = None,
        verbosity: Optional[str] = None,
        max_retries: int = 2,
        timeout: float = 60.0,
        allow_temperature_drop: bool = True,
    ):
        """
        Args:
            model: Azure *deployment* name (e.g. "gpt-5.6-sol-2"), not the upstream model id.
            api_key: Defaults to ``OPENAI_API_KEY``.
            base_url: Defaults to ``OPENAI_ENDPOINT``; must end in ``/openai/v1``.
            json_schema: Optional ``{"name", "schema", ...}`` for strict structured output.
            reasoning_effort: "none" / "low" / "medium" / "high" (levels depend on the deployment); omitted when None.
            verbosity: "low" / "medium" / "high"; omitted when None.
            max_retries: Passed to the OpenAI client (transport-level retries).
            timeout: Per-request timeout in seconds.
            allow_temperature_drop: If False, a deployment that rejects `temperature` raises
                instead of silently running at its default (use when temperature is the variable).
        """
        from openai import OpenAI  # imported lazily so the module is importable without creds

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        resolved_url = base_url or os.getenv("OPENAI_ENDPOINT")
        if not resolved_key:
            raise ValueError("No API key: pass api_key or set OPENAI_API_KEY (see .env).")
        if not resolved_url:
            raise ValueError("No endpoint: pass base_url or set OPENAI_ENDPOINT (see .env).")

        self._model = model
        self._client = OpenAI(
            base_url=resolved_url,
            api_key=resolved_key,
            max_retries=int(max_retries),
            timeout=float(timeout),
        )
        self._json_schema = json_schema
        self._reasoning_effort = reasoning_effort
        self._verbosity = verbosity
        # Flipped to False the first time the deployment rejects `temperature`.
        self._send_temperature = True
        self._allow_temperature_drop = bool(allow_temperature_drop)

    @staticmethod
    def _split_messages(messages: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, str]]]:
        """System messages become `instructions`; everything else stays in `input`."""
        instructions: List[str] = []
        rest: List[Dict[str, str]] = []
        for m in messages or []:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            if role == "system":
                instructions.append(content)
            else:
                rest.append({"role": role, "content": content})
        return "\n\n".join(instructions).strip(), rest

    def _text_param(self) -> Optional[Dict[str, Any]]:
        """`format` (structured output) and `verbosity` share the single `text` parameter."""
        text: Dict[str, Any] = {}
        if self._json_schema:
            text["format"] = {
                "type": "json_schema",
                "name": self._json_schema.get("name", "structured_output"),
                "strict": bool(self._json_schema.get("strict", True)),
                "schema": self._json_schema["schema"],
            }
        if self._verbosity:
            text["verbosity"] = self._verbosity
        return text or None

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Returns ``(text, usage)``. Raises on transport/API errors so the caller can record them;
        an `incomplete` response (reasoning tokens exhausted the output budget) returns whatever
        text arrived, which is usually empty and triggers the caller's retry.
        """
        instructions, input_messages = self._split_messages(messages)

        kwargs: Dict[str, Any] = {"model": self._model, "input": input_messages}
        if instructions:
            kwargs["instructions"] = instructions
        if max_tokens:
            kwargs["max_output_tokens"] = int(max_tokens)
        if self._reasoning_effort:
            kwargs["reasoning"] = {"effort": self._reasoning_effort}
        text_param = self._text_param()
        if text_param:
            kwargs["text"] = text_param
        if temperature is not None and self._send_temperature:
            kwargs["temperature"] = float(temperature)

        try:
            response = self._client.responses.create(**kwargs)
        except Exception as e:
            # Reasoning deployments reject `temperature` outright; drop it and retry once.
            if (self._allow_temperature_drop and self._send_temperature
                    and "temperature" in str(e).lower()):
                print("  NOTE: deployment rejects `temperature`; continuing without it.")
                self._send_temperature = False
                kwargs.pop("temperature", None)
                response = self._client.responses.create(**kwargs)
            else:
                raise

        if getattr(response, "status", None) == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", "unknown")
            print(f"  WARNING: incomplete response ({reason}); consider raising --max-tokens.")

        usage = getattr(response, "usage", None)
        token_usage = {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return (response.output_text or ""), token_usage
