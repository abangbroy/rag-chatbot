from pathlib import Path

import pytest

from rag.llm import RetryPolicy, _call_with_retry, _is_transient
from tests.conftest import make_config


def test_is_transient_matches_rate_limit_keywords():
    assert _is_transient(Exception("429 Too Many Requests"))
    assert _is_transient(Exception("RESOURCE_EXHAUSTED"))
    assert _is_transient(Exception("rate limit exceeded"))
    assert _is_transient(Exception("quota exceeded"))
    assert not _is_transient(Exception("invalid argument"))
    assert not _is_transient(Exception("model not found"))


def test_retry_policy_sleep_uses_backoff(monkeypatch):
    policy = RetryPolicy(max_retries=3, base_seconds=1.0, jitter=0.0)
    slept = []

    def fake_sleep(secs):
        slept.append(secs)

    monkeypatch.setattr("time.sleep", fake_sleep)
    policy.sleep(1)
    policy.sleep(2)
    policy.sleep(3)
    assert slept == [1.0, 2.0, 4.0]


def test_retry_policy_from_config(tmp_path: Path):
    cfg = make_config(tmp_path, max_retries=5, retry_base_seconds=2.0)
    policy = RetryPolicy.from_config(cfg)
    assert policy.max_retries == 5
    assert policy.base_seconds == 2.0


def test_get_judge_decoupled_from_stub(tmp_path: Path, monkeypatch):
    """A stub generator with a real key + SDK configured should still get a real judge."""
    import importlib.util

    if importlib.util.find_spec("google.generativeai") is None:
        pytest.skip("google.generativeai not installed - cannot construct GeminiProvider")
    from rag.llm import get_judge

    monkeypatch.setenv("GEMINI_API_KEY", "x" * 20)
    cfg = make_config(tmp_path, provider="stub", judge_provider="auto")
    judge = get_judge(cfg)
    assert judge is not None
    assert type(judge).__name__ == "GeminiProvider"


def test_get_judge_auto_falls_back_to_any_key(tmp_path: Path, monkeypatch):
    from rag.llm import get_judge

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = make_config(tmp_path, provider="stub", judge_provider="auto")
    assert get_judge(cfg) is None


def test_ollama_provider_requires_no_key(tmp_path: Path, monkeypatch):
    from rag.llm import OllamaProvider

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = make_config(tmp_path, provider="ollama")
    # Construction must not raise MissingKeyError.
    provider = OllamaProvider(cfg, retry=RetryPolicy(max_retries=0, base_seconds=0))
    assert provider.model == "llama3.2"


def test_gemini_missing_key_raises(tmp_path: Path, monkeypatch):
    from rag.llm import GeminiProvider, MissingKeyError

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = make_config(tmp_path, provider="gemini")
    with pytest.raises(MissingKeyError):
        GeminiProvider(cfg)


def test_call_with_retry_retries_transient_then_succeeds(monkeypatch):
    policy = RetryPolicy(max_retries=3, base_seconds=1.0, jitter=0.0)
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise Exception("429 Too Many Requests")
        return "ok"

    assert _call_with_retry(policy, "flaky", flaky) == "ok"
    assert calls["n"] == 3


def test_call_with_retry_gives_up_after_max(monkeypatch):
    policy = RetryPolicy(max_retries=2, base_seconds=1.0, jitter=0.0)
    monkeypatch.setattr("time.sleep", lambda _: None)

    def always_fail():
        raise Exception("rate limit hit")

    with pytest.raises(Exception, match="rate limit"):
        _call_with_retry(policy, "always_fail", always_fail)


def test_call_with_retry_does_not_retry_nontransient(monkeypatch):
    policy = RetryPolicy(max_retries=3, base_seconds=1.0, jitter=0.0)
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = {"n": 0}

    def bad_request():
        calls["n"] += 1
        raise Exception("invalid argument")

    with pytest.raises(Exception, match="invalid argument"):
        _call_with_retry(policy, "bad_request", bad_request)
    assert calls["n"] == 1  # no retries for non-transient errors
