from __future__ import annotations

import logging
import random
import time
from typing import Protocol

from rag.config import AppConfig, llm_api_key

log = logging.getLogger(__name__)


class RateLimitedError(Exception):
    """LLM provider rate-limited us. Callers should surface 429 to the user."""


class MissingKeyError(Exception):
    pass


class LLMProvider(Protocol):
    def complete(self, system: str, user: str) -> str: ...
    def stream(self, system: str, user: str) -> object:  # yields str tokens
        ...


class RetryPolicy:
    """Exponential backoff with jitter for transient LLM failures."""

    def __init__(self, max_retries: int, base_seconds: float, jitter: float = 0.3) -> None:
        self.max_retries = max_retries
        self.base_seconds = base_seconds
        self.jitter = jitter

    @classmethod
    def from_config(cls, cfg: AppConfig) -> RetryPolicy:
        return cls(max_retries=cfg.max_retries, base_seconds=cfg.retry_base_seconds)

    def sleep(self, attempt: int) -> None:
        # attempt is 1-based; first retry waits base * 1, then base * 2, etc.
        delay = self.base_seconds * (2 ** (attempt - 1))
        if self.jitter:
            delay *= 1 + random.uniform(-self.jitter, self.jitter)
        log.info("retrying LLM call (attempt %d) in %.1fs", attempt + 1, delay)
        time.sleep(delay)


def _is_transient(exc: Exception) -> bool:
    msg = str(exc)
    lowered = msg.lower()
    return any(
        key in lowered
        for key in (
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
            "rate_limit",
            "insufficient_quota",
            "temporarily unavailable",
            "timeout",
            "connection error",
            "connection reset",
            "server error",
            "5",
        )
    )


def _call_with_retry(retry: RetryPolicy, label: str, fn):
    """Run fn() with exponential backoff on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(retry.max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log.error("%s failed: %s", label, exc, exc_info=True)
            if not _is_transient(exc) or attempt >= retry.max_retries:
                raise
            retry.sleep(attempt + 1)
    raise last_exc  # type: ignore[misc]


class GeminiProvider:
    def __init__(self, cfg: AppConfig, retry: RetryPolicy | None = None) -> None:
        key = llm_api_key(cfg)
        if not key:
            raise MissingKeyError("GEMINI_API_KEY missing - run: python main.py --setup")
        import google.generativeai as genai

        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(
            cfg.gemini_model,
            system_instruction=None,
        )
        self._genai = genai
        self.cfg = cfg
        self.retry = retry or RetryPolicy.from_config(cfg)

    def complete(self, system: str, user: str) -> str:
        return _call_with_retry(
            self.retry,
            "gemini generate_content",
            lambda: self.model.generate_content(contents=f"{system}\n\n{user}").text or "",
        )

    def stream(self, system: str, user: str) -> object:
        def _stream():
            stream = self.model.generate_content(contents=f"{system}\n\n{user}", stream=True)
            return (chunk.text or "" for chunk in stream)

        return _call_with_retry(self.retry, "gemini stream", _stream)


class OpenAIProvider:
    def __init__(self, cfg: AppConfig, retry: RetryPolicy | None = None) -> None:
        key = llm_api_key(cfg)
        if not key:
            raise MissingKeyError("OPENAI_API_KEY missing - add it to .env")
        from openai import OpenAI

        self.client = OpenAI(api_key=key)
        self.model = cfg.openai_model
        self.cfg = cfg
        self.retry = retry or RetryPolicy.from_config(cfg)

    def complete(self, system: str, user: str) -> str:
        def _complete():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""

        return _call_with_retry(self.retry, "openai chat completion", _complete)

    def stream(self, system: str, user: str) -> object:
        def _stream():
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                stream=True,
            )
            return (chunk.choices[0].delta.content or "" for chunk in stream)

        return _call_with_retry(self.retry, "openai stream", _stream)


class OllamaProvider:
    """Local Ollama via its HTTP API (no API key)."""

    def __init__(self, cfg: AppConfig, retry: RetryPolicy | None = None) -> None:
        self.cfg = cfg
        self.retry = retry or RetryPolicy.from_config(cfg)
        self.model = cfg.ollama_model
        self.base_url = cfg.ollama_base_url.rstrip("/")
        self._import_httpx()

    def _import_httpx(self) -> None:
        import httpx  # noqa: F401

    def complete(self, system: str, user: str) -> str:
        import httpx

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }

        def _complete():
            with httpx.Client(timeout=120) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json().get("message", {}).get("content", "")

        return _call_with_retry(self.retry, "ollama chat", _complete)

    def stream(self, system: str, user: str) -> object:
        import httpx

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
        }
        last_exc: Exception | None = None
        for attempt in range(self.retry.max_retries + 1):
            try:
                with httpx.Client(timeout=120) as client:
                    with client.stream("POST", url, json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            import json as _json

                            try:
                                chunk = _json.loads(line)
                            except ValueError:
                                continue
                            yield chunk.get("message", {}).get("content", "")
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                log.error("ollama stream failed: %s", exc, exc_info=True)
                if not _is_transient(exc) or attempt >= self.retry.max_retries:
                    raise
                self.retry.sleep(attempt + 1)
        raise last_exc  # type: ignore[misc]


class StubProvider:
    def __init__(self, cfg: AppConfig | None = None) -> None:
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        first_context = ""
        for line in user.splitlines():
            if line.startswith("[1]"):
                first_context = line[3:].strip()
                break
        summary = " ".join(first_context.split()[:40])
        return f"Based on the indexed documents [1]: {summary}."

    def stream(self, system: str, user: str) -> object:
        text = self.complete(system, user)
        for i in range(0, len(text), 4):
            yield text[i : i + 4]


def get_provider(cfg: AppConfig, retry: RetryPolicy | None = None) -> LLMProvider:
    if cfg.provider == "openai":
        return OpenAIProvider(cfg, retry=retry)
    if cfg.provider == "ollama":
        return OllamaProvider(cfg, retry=retry)
    if cfg.provider == "stub":
        return StubProvider(cfg)
    return GeminiProvider(cfg, retry=retry)


def get_judge(cfg: AppConfig, retry: RetryPolicy | None = None) -> LLMProvider | None:
    """Return a provider used to *judge* evals, decoupled from the generator.

    `judge_provider: auto` (default) uses the generator's provider — but when the
    generator is a free/local stub, auto falls back to a real provider if one is
    configured, so evals aren't judged by the thing they're testing.
    """
    choice = cfg.judge_provider
    if choice == "stub":
        return StubProvider(cfg)
    if choice != "auto":
        # Judge with a specific provider regardless of the generator's.
        judge_cfg = _with_provider(cfg, choice)
        return get_provider(judge_cfg, retry=retry)
    # auto: prefer a real, configured provider over the generator.
    if cfg.provider in {"gemini", "openai"} and llm_api_key(cfg):
        return get_provider(cfg, retry=retry)
    if cfg.provider == "ollama":
        return get_provider(cfg, retry=retry)
    # generator is stub or keyless; look for any real key + SDK available.
    if os_has_key("GEMINI_API_KEY") and _module_available("google.generativeai"):
        return GeminiProvider(_with_provider(cfg, "gemini"), retry=retry)
    if os_has_key("OPENAI_API_KEY") and _module_available("openai"):
        return OpenAIProvider(_with_provider(cfg, "openai"), retry=retry)
    return None


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def os_has_key(name: str) -> bool:
    import os

    return bool(os.environ.get(name))


def _with_provider(cfg: AppConfig, provider: str) -> AppConfig:
    """Copy cfg with a different provider (for decoupled judges)."""
    import dataclasses

    return dataclasses.replace(cfg, provider=provider, judge_provider=provider)
