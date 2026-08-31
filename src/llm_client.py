"""Provider wrapper that records latency, token usage, and estimated cost."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from src.config import gemini_api_base, llm_api_base, llm_api_key, llm_provider
from src.observability import log_llm_call
from src.pricing import estimate_cost_usd
from src.schemas import LLMResponse, LLMUsage


class LLMClientError(RuntimeError):
    """Raised when the configured LLM provider cannot complete a request."""


def _usage_from_response(payload: dict[str, Any]) -> LLMUsage:
    usage = payload.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or input_tokens + output_tokens)
    return LLMUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _usage_from_gemini_response(payload: dict[str, Any]) -> LLMUsage:
    usage = payload.get("usageMetadata") or {}
    input_tokens = int(usage.get("promptTokenCount") or 0)
    output_tokens = int(usage.get("candidatesTokenCount") or 0)
    total_tokens = int(usage.get("totalTokenCount") or input_tokens + output_tokens)
    return LLMUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _content_from_response(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    raise LLMClientError("LLM response did not include message content")


def _content_from_gemini_response(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        block_reason = (payload.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise LLMClientError(f"Gemini blocked the prompt: {block_reason}")
        raise LLMClientError("Gemini response did not include candidates")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    texts = [part.get("text", "") for part in parts if isinstance(part.get("text"), str)]
    content = "".join(texts).strip()
    if content:
        return content
    raise LLMClientError("Gemini response did not include text content")


def _gemini_request_body(
    *,
    messages: list[dict[str, str]],
    temperature: float,
    response_format: dict[str, str] | None,
) -> dict[str, Any]:
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role", "user")
        text = message.get("content", "")
        if role == "system":
            system_parts.append({"text": text})
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}
    if response_format == {"type": "json_object"}:
        body["generationConfig"]["responseMimeType"] = "application/json"
    return body


class LLMClient:
    """Small OpenAI-compatible chat-completions client with JSONL logging."""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        provider: str | None = None,
    ) -> None:
        self.provider = (provider or llm_provider()).lower()
        self.api_key = api_key if api_key is not None else llm_api_key()
        self.api_base = api_base or (
            gemini_api_base() if self.provider == "gemini" else llm_api_base()
        )

    def chat(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        response_format: dict[str, str] | None = None,
        case_id: str | None = None,
        timeout_seconds: int = 30,
    ) -> LLMResponse:
        """Call the configured model and log latency, usage, and estimated cost."""
        if not self.api_key:
            if self.provider == "gemini":
                raise LLMClientError("Missing GEMINI_API_KEY")
            raise LLMClientError("Missing OPENAI_API_KEY or LLM_API_KEY")

        if self.provider == "gemini":
            return self._chat_gemini(
                stage=stage,
                model=model,
                messages=messages,
                temperature=temperature,
                response_format=response_format,
                case_id=case_id,
                timeout_seconds=timeout_seconds,
            )
        return self._chat_openai(
            stage=stage,
            model=model,
            messages=messages,
            temperature=temperature,
            response_format=response_format,
            case_id=case_id,
            timeout_seconds=timeout_seconds,
        )

    def _chat_openai(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, str] | None,
        case_id: str | None,
        timeout_seconds: int,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            body["response_format"] = response_format

        started = time.perf_counter()
        usage = LLMUsage()
        estimated_cost = 0.0
        try:
            request = urllib.request.Request(
                self.api_base,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))

            latency_ms = round((time.perf_counter() - started) * 1000)
            usage = _usage_from_response(payload)
            estimated_cost = estimate_cost_usd(model, usage)
            content = _content_from_response(payload)
            log_llm_call(
                stage=stage,
                model=model,
                latency_ms=latency_ms,
                usage=usage,
                estimated_cost_usd=estimated_cost,
                success=True,
                case_id=case_id,
            )
            return LLMResponse(
                content=content,
                model=model,
                usage=usage,
                latency_ms=latency_ms,
                estimated_cost_usd=estimated_cost,
                raw=payload,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, LLMClientError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000)
            log_llm_call(
                stage=stage,
                model=model,
                latency_ms=latency_ms,
                usage=usage,
                estimated_cost_usd=estimated_cost,
                success=False,
                case_id=case_id,
                error=str(exc),
            )
            raise LLMClientError(str(exc)) from exc

    def _chat_gemini(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, str] | None,
        case_id: str | None,
        timeout_seconds: int,
    ) -> LLMResponse:
        body = _gemini_request_body(
            messages=messages,
            temperature=temperature,
            response_format=response_format,
        )
        endpoint = f"{self.api_base.rstrip('/')}/models/{model}:generateContent"
        started = time.perf_counter()
        usage = LLMUsage()
        estimated_cost = 0.0
        try:
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))

            latency_ms = round((time.perf_counter() - started) * 1000)
            usage = _usage_from_gemini_response(payload)
            estimated_cost = estimate_cost_usd(model, usage)
            content = _content_from_gemini_response(payload)
            log_llm_call(
                stage=stage,
                model=model,
                latency_ms=latency_ms,
                usage=usage,
                estimated_cost_usd=estimated_cost,
                success=True,
                case_id=case_id,
                extra={"provider": "gemini"},
            )
            return LLMResponse(
                content=content,
                model=model,
                usage=usage,
                latency_ms=latency_ms,
                estimated_cost_usd=estimated_cost,
                raw=payload,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, LLMClientError) as exc:
            latency_ms = round((time.perf_counter() - started) * 1000)
            log_llm_call(
                stage=stage,
                model=model,
                latency_ms=latency_ms,
                usage=usage,
                estimated_cost_usd=estimated_cost,
                success=False,
                case_id=case_id,
                error=str(exc),
                extra={"provider": "gemini"},
            )
            raise LLMClientError(str(exc)) from exc

    def chat_json(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, str]],
        case_id: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Call the model in JSON-object mode and parse the response."""
        response = self.chat(
            stage=stage,
            model=model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"},
            case_id=case_id,
            timeout_seconds=timeout_seconds,
        )
        try:
            return json.loads(response.content)
        except json.JSONDecodeError as exc:
            raise LLMClientError("LLM returned invalid JSON") from exc
