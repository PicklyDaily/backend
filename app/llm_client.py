from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .config import SETTINGS


class LLMConfigurationError(RuntimeError):
    pass


class LLMServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolCallResult:
    name: str
    arguments: dict[str, Any]


class OpenAICompatibleLLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = SETTINGS.llm_base_url,
        model: str = SETTINGS.llm_model,
        reasoning_effort: str | None = SETTINGS.llm_reasoning_effort,
        timeout_sec: int = SETTINGS.llm_timeout_sec,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort.strip() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None
        self.timeout_sec = timeout_sec

    def create_tool_call(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        temperature: float = 0.2,
        timeout_sec: float | None = None,
    ) -> ToolCallResult:
        if not self.api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is required for the LLM conversation engine.")
        self._validate_reasoning_effort()

        payload = {
            "model": self.model,
            "messages": list(messages),
            "tools": list(tools),
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if not self.model.startswith("gpt-5"):
            payload["temperature"] = temperature
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec if timeout_sec is None else timeout_sec) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise LLMServiceError(f"LLM request failed with HTTP {exc.code}: {detail[:500]}") from exc
        except Exception as exc:
            raise LLMServiceError(f"LLM request failed: {exc}") from exc

        try:
            message = body["choices"][0]["message"]
            tool_calls = message["tool_calls"]
            if len(tool_calls) != 1:
                raise ValueError(f"expected exactly one tool call, got {len(tool_calls)}")
            tool_call = tool_calls[0]
            name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])
        except Exception as exc:
            raise LLMServiceError(f"LLM response did not contain a valid tool call: {body}") from exc

        return ToolCallResult(name=name, arguments=arguments)

    def _validate_reasoning_effort(self) -> None:
        if self.reasoning_effort is None:
            return
        supported = {"none", "minimal", "low", "medium", "high", "xhigh"}
        if self.reasoning_effort not in supported:
            raise LLMConfigurationError(
                f"Unsupported OPENAI_REASONING_EFFORT '{self.reasoning_effort}'. Supported values: {sorted(supported)}."
            )

        if self.reasoning_effort == "none" and self.model in {"gpt-5", "gpt-5-mini", "gpt-5-nano"}:
            raise LLMConfigurationError(
                f"reasoning_effort=none is not supported for {self.model}. "
                "Use gpt-5.4-nano for the newer nano line, or switch to gpt-5.1/gpt-5.2 for none."
            )
