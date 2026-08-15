from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml
from dotenv import load_dotenv

TOKEN_TO_CHAR = 4

PROVIDERS = {"gemini", "openai", "ollama", "stub"}
JUDGE_CHOICES = {"auto"} | PROVIDERS


class PreflightState(Enum):
    OK = "ok"
    NO_DOCUMENTS = "no_documents"
    MISSING_KEY = "missing_key"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class AppConfig:
    root: Path
    chunk_target_tokens: int = 400
    chunk_overlap_tokens: int = 64
    top_k: int = 5
    refusal_similarity_threshold: float = 0.30
    provider: str = "gemini"
    gemini_model: str = "gemini-2.0-flash"
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    max_retries: int = 3
    retry_base_seconds: float = 1.0
    judge_provider: str = "auto"  # auto | gemini | openai | ollama | stub
    judge_model: str | None = None
    evals_corpus: str = "generic"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    documents_dir_override: Path | None = None
    chroma_dir_override: Path | None = None

    @property
    def documents_dir(self) -> Path:
        return self.documents_dir_override or (self.root / "documents")

    @property
    def chroma_dir(self) -> Path:
        return self.chroma_dir_override or (self.root / ".chroma")

    @property
    def chunk_target_chars(self) -> int:
        return self.chunk_target_tokens * TOKEN_TO_CHAR

    @property
    def chunk_overlap_chars(self) -> int:
        return self.chunk_overlap_tokens * TOKEN_TO_CHAR

    @property
    def llm_model(self) -> str:
        if self.provider == "openai":
            return self.openai_model
        if self.provider == "ollama":
            return self.ollama_model
        return self.gemini_model

    def __post_init__(self) -> None:
        _validate(self)


def load_config(root: Path | None = None) -> AppConfig:
    root = root or Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")
    data: dict = {}
    config_path = root / "config.yaml"
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    rag = data.get("rag") or {}
    llm = data.get("llm") or {}
    api = data.get("api") or {}
    evals = data.get("evals") or {}

    def pick(name: str, env_var: str, yaml_val, default):
        env_val = _env(env_var)
        if env_val:
            return env_val
        if yaml_val is not None:
            return yaml_val
        return default

    provider = str(pick("provider", "RAG_LLM_PROVIDER", llm.get("provider"), "gemini")).lower()
    documents_dir = Path(_env("RAG_DOCUMENTS_DIR")) if _env("RAG_DOCUMENTS_DIR") else None
    chroma_dir = Path(_env("RAG_CHROMA_DIR")) if _env("RAG_CHROMA_DIR") else None

    cfg = AppConfig(
        root=root,
        chunk_target_tokens=int(
            pick(
                "chunk_target_tokens",
                "RAG_CHUNK_TARGET_TOKENS",
                rag.get("chunk_target_tokens"),
                400,
            )
        ),
        chunk_overlap_tokens=int(
            pick(
                "chunk_overlap_tokens",
                "RAG_CHUNK_OVERLAP_TOKENS",
                rag.get("chunk_overlap_tokens"),
                64,
            )
        ),
        top_k=int(pick("top_k", "RAG_TOP_K", rag.get("top_k"), 5)),
        refusal_similarity_threshold=float(
            pick(
                "refusal_similarity_threshold",
                "RAG_REFUSAL_SIMILARITY_THRESHOLD",
                rag.get("refusal_similarity_threshold"),
                0.30,
            )
        ),
        provider=provider,
        gemini_model=str(
            pick("gemini_model", "RAG_GEMINI_MODEL", llm.get("gemini_model"), "gemini-2.0-flash")
        ),
        openai_model=str(
            pick("openai_model", "RAG_OPENAI_MODEL", llm.get("openai_model"), "gpt-4o-mini")
        ),
        ollama_model=str(
            pick("ollama_model", "RAG_OLLAMA_MODEL", llm.get("ollama_model"), "llama3.2")
        ),
        ollama_base_url=str(
            pick(
                "ollama_base_url",
                "RAG_OLLAMA_BASE_URL",
                llm.get("ollama_base_url"),
                "http://localhost:11434",
            )
        ),
        max_retries=int(pick("max_retries", "RAG_LLM_MAX_RETRIES", llm.get("max_retries"), 3)),
        retry_base_seconds=float(
            pick(
                "retry_base_seconds",
                "RAG_LLM_RETRY_BASE_SECONDS",
                llm.get("retry_base_seconds"),
                1.0,
            )
        ),
        judge_provider=str(
            pick("judge_provider", "RAG_JUDGE_PROVIDER", evals.get("judge_provider"), "auto")
        ).lower(),
        judge_model=str(
            pick("judge_model", "RAG_JUDGE_MODEL", evals.get("judge_model"), "")
        ).strip() or None,
        evals_corpus=str(pick("corpus", "RAG_EVALS_CORPUS", evals.get("corpus"), "generic")),
        api_host=str(pick("host", "RAG_API_HOST", api.get("host"), "127.0.0.1")),
        api_port=int(pick("port", "RAG_API_PORT", api.get("port"), 8000)),
        documents_dir_override=documents_dir,
        chroma_dir_override=chroma_dir,
    )
    # RAG_LLM_MODEL overrides whichever provider is active.
    model_env = _env("RAG_LLM_MODEL")
    if model_env:
        if cfg.provider == "openai":
            cfg.openai_model = model_env
        elif cfg.provider == "ollama":
            cfg.ollama_model = model_env
        else:
            cfg.gemini_model = model_env
    _validate(cfg)
    return cfg


def _validate(cfg: AppConfig) -> None:
    if cfg.chunk_overlap_tokens >= cfg.chunk_target_tokens:
        raise ValueError(
            "config.yaml: chunk_overlap_tokens must be smaller than chunk_target_tokens"
        )
    if cfg.top_k < 1:
        raise ValueError("config.yaml: top_k must be >= 1")
    if not 0.0 <= cfg.refusal_similarity_threshold <= 1.0:
        raise ValueError("config.yaml: refusal_similarity_threshold must be between 0 and 1")
    if cfg.provider not in PROVIDERS:
        providers = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"config.yaml: unknown llm provider '{cfg.provider}' (use {providers})")
    if cfg.judge_provider not in JUDGE_CHOICES:
        raise ValueError(
            f"config.yaml: unknown judge_provider '{cfg.judge_provider}' (use auto or a provider)"
        )
    if cfg.max_retries < 0:
        raise ValueError("config.yaml: max_retries must be >= 0")
    if cfg.retry_base_seconds < 0:
        raise ValueError("config.yaml: retry_base_seconds must be >= 0")
    if not cfg.ollama_base_url.startswith("http://") and not cfg.ollama_base_url.startswith("https://"):
        raise ValueError("config.yaml: ollama_base_url must start with http:// or https://")


def provider_requires_key(provider: str) -> bool:
    return provider in {"gemini", "openai"}


def llm_api_key(cfg: AppConfig) -> str | None:
    if cfg.provider == "gemini":
        return os.environ.get("GEMINI_API_KEY") or None
    if cfg.provider == "openai":
        return os.environ.get("OPENAI_API_KEY") or None
    return None  # ollama / stub need no key


def has_documents(cfg: AppConfig) -> bool:
    from rag.loaders import is_supported

    if not cfg.documents_dir.exists():
        return False
    return any(
        is_supported(p) and not p.name.startswith("HOW_TO")
        for p in cfg.documents_dir.iterdir()
        if p.is_file()
    )


def preflight(cfg: AppConfig) -> tuple[PreflightState, str]:
    if not has_documents(cfg):
        return (
            PreflightState.NO_DOCUMENTS,
            "No documents found.\n"
            "  1. Add .md or .txt files to the documents/ folder\n"
            '     (for .pdf/.docx/.html first run: pip install ".[docs]")\n'
            "  2. Then run: python main.py",
        )
    if provider_requires_key(cfg.provider) and not llm_api_key(cfg):
        if cfg.provider == "gemini":
            return (
                PreflightState.MISSING_KEY,
                "No GEMINI_API_KEY found.\n"
                "  1. Get a free key: https://aistudio.google.com/app/apikey\n"
                "  2. Run: python main.py --setup\n"
                "     (or copy .env.example to .env and paste the key there)",
            )
        return (
            PreflightState.MISSING_KEY,
            f"No API key found for provider '{cfg.provider}'. Add it to .env and rerun.",
        )
    if cfg.provider == "ollama" and cfg.ollama_base_url.startswith("http://localhost"):
        # Local Ollama: keyless, but surface the connection as part of readiness.
        pass
    return PreflightState.OK, "Ready."


def setup_logging(root: Path) -> None:
    log_dir = root / ".logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="{asctime} {name} {levelname} {funcName} {message}",
        style="{",
        handlers=[
            logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
