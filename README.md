# rag-chatbot

**Drop your documents in a folder, run one command, chat with them — with citations, and a real evals harness that measures the answers.**

Not a framework, not a hosted service: a small, honest, $0-cost RAG app you fully own.

- Answers cite `[n]` sources traceable to your files
- Says **"I don't have a source for that."** instead of hallucinating
- Ships with an evals harness (faithfulness / relevancy / citation coverage / refusal accuracy / reference coverage)
- Streaming answers (`/ask/stream` SSE + token-streamed UI)
- No LangChain (by choice — small, debuggable surface)

## Quickstart (4 steps)

```bash
# 1. clone
git clone https://github.com/<you>/rag-chatbot && cd rag-chatbot

# 2. install (Python 3.11+)
pip install .

# 3. get a free key and set it up (guided)
#    key: https://aistudio.google.com/app/apikey
python main.py --setup

# 4. add documents and chat
#    put .md / .txt files into documents/  (or upload them in the app)
python main.py
```

Other modes:

| Command | What it does |
|---|---|
| `python main.py` | preflight → (re)index `documents/` → chat UI on localhost |
| `python main.py --ingest` | (re)index `documents/` only |
| `python main.py --api` | REST API on `127.0.0.1:8000` (`/docs` for OpenAPI) |
| `python main.py --eval` | run the evals harness → score table + `evals/results.json` |
| `python main.py --setup` | guided API-key setup + embedding-model download |
| `python main.py --calibrate` | measure on-topic vs off-topic similarity → pick the refusal threshold |

## Supported document formats

| Format | Needs |
|---|---|
| `.md`, `.markdown`, `.txt` | nothing — works out of the box |
| `.pdf`, `.docx`, `.html` | `pip install ".[docs]"` (the app tells you if it hits a file it can't read yet) |

You can also upload files directly in the app's sidebar — no terminal needed.

## Architecture

```text
documents/ (your files) ──▶ ingest: load → chunk → embed (local MiniLM) ──▶ Chroma (.chroma/, file-backed)
                                                                               │ top-k cosine
USER QUESTION ──▶ embed ──▶ retrieve ──▶ build cited prompt ──▶ Gemini free tier ──▶ answer + [n] citations
                         │                                     ▲
                         └── similarity too low ────────────────┴── "I don't have a source for that."

EVALS (offline): golden questions ──▶ same pipeline ──▶ faithfulness / relevancy / citation coverage / refusal accuracy / reference coverage
```

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`, local and free (no API calls).
- **LLM**: Google Gemini free tier by default; switch `llm.provider` in `config.yaml` — `openai`, `ollama` (fully local, no API), or `stub` (offline testing).
- **Chunking**: heading-aware with sentence overlap (`config.yaml` — tune and re-run `--ingest`).
- **Change detection**: content-hash based (sha256), so edits re-index only changed files.
- No auth by design — everything binds to `127.0.0.1`. **Do not expose publicly without adding auth.**

## REST API

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What does the handbook say about onboarding?"}'
```

```jsonc
{
  "answer": "New employees complete onboarding in the first week [1]...",
  "refusal": false,
  "sources": [
    { "n": 1, "title": "Employee Handbook", "source_file": "handbook.md",
      "section": "Onboarding", "snippet": "...", "chunk_id": "handbook.md::1" }
  ],
  "latency_ms": 1834
}
```

Errors: `422` bad input · `429` LLM rate-limited (with retry/backoff) · `503` nothing indexed / key missing · `500` internal (request id in body, details in `.logs/app.log`).

### Streaming

`POST /ask/stream` returns a Server-Sent Events stream:

```
event: meta
data: {"refusal": false, "sources": [], "retrieval_ms": 120, "context_count": 5}

event: token
data: {"text": "New employees "}

event: token
data: {"text": "complete onboarding [1]..."}

event: done
data: {"answer": "...", "refusal": false, "sources": [...], "latency_ms": 1834}
```

Events: `meta` (before generation) → `token`* → `done` (final result) — or `error` (`rate_limited` / `internal_error` with request id). The Streamlit UI streams tokens live.

## Evals — the part most RAG demos skip

```bash
python main.py --eval          # or: pip install ".[evals]" for ragas support
```

The golden set (`evals/golden_generic.jsonl`) is corpus-agnostic: grounded questions with **real human-written reference answers** plus **refusal probes** (off-topic questions the bot *should* refuse). Scores:

| Metric | Meaning |
|---|---|
| faithfulness | judge-scored: does every claim follow from retrieved chunks? |
| answer_relevancy | judge-scored: is the answer on-topic? |
| reference_coverage | judge-scored: does the answer cover the human-written gold answer? |
| citation_coverage | deterministic: every `[n]` maps to a retrieved chunk |
| refusal_accuracy | deterministic: off-topic questions get refused, on-topic don't |

**Decoupled judge (anti self-grading):** by default the judge is a *different* provider than the generator. Set `evals.judge_provider` in `config.yaml` (`auto` | `gemini` | `openai` | `ollama` | `stub`) — choose a different model from the generator for the strongest signal. With `stub` generator + no real key, evals still run but judge scores are `n/a`.

**Corpus-specific golden sets:** set `evals.corpus: <name>` in `config.yaml` and drop a `evals/corpus/<name>.jsonl` file to score your own domain questions.

**CI gate:** `python main.py --eval` exits `2` if faithfulness or relevancy drops below thresholds (`RAG_EVALS_MIN_FAITHFULNESS` / `RAG_EVALS_MIN_RELEVANCY`, default `0.6`). Wire it into CI to fail a build when quality regresses.

### Results

| run | embedder | LLM | faithfulness | relevancy | citation_cov | refusal_acc | reference_cov |
|---|---|---|---|---|---|---|---|
| *(run `--eval` and paste your row here)* | MiniLM | gemini-2.0-flash | — | — | — | — | — |

`evals/results.json` is generated per run (not committed with real keys/scores — run it on your own corpus).

## Calibrating the refusal threshold

The default `refusal_similarity_threshold: 0.30` is a starting point. Measure the real similarity distribution on your corpus:

```bash
python main.py --calibrate
# On-topic top similarity  : n=5 mean=0.52 min=0.41 max=0.63
# Off-topic top similarity : n=5 mean=0.11 min=0.05 max=0.19
# Suggested threshold: 0.300 (midpoint: worst on-topic 0.41, best off-topic 0.19)
```

## Configuration

`config.yaml` holds chunking, retrieval, LLM provider, evals judge, and API settings. Every value can be overridden by env vars (see `.env.example`): `RAG_LLM_PROVIDER`, `RAG_LLM_MODEL`, `RAG_TOP_K`, `RAG_REFUSAL_SIMILARITY_THRESHOLD`, `RAG_LLM_MAX_RETRIES`, `RAG_JUDGE_PROVIDER`, `RAG_EVALS_CORPUS`, `RAG_API_HOST`, `RAG_DOCUMENTS_DIR`, `RAG_CHROMA_DIR`, and more.

## Privacy & security (honest notes)

- **Local option**: `llm.provider: ollama` runs the LLM fully locally — no document text ever leaves your machine. Gemini/OpenAI send the question + retrieved chunks to their API.
- **PII warning**: during ingest, the app scans for email/phone/NRIC-like patterns and prints a warning before you index personal data — a reminder that it will be sent to your LLM provider.
- **Prompt injection**: document text is treated as data, not instructions — but no local filter is bulletproof. Don't index untrusted documents and expose the API publicly at the same time.
- **No auth**: local personal tool. Add auth before any public deployment (the Dockerfile binds to `0.0.0.0` only when you override `RAG_API_HOST` — the default stays `127.0.0.1`).
- **Secrets**: API keys live in `.env` (gitignored). Never commit it.

## Deployment

```bash
docker compose up --build        # API on :8000 + Streamlit UI on :8501
docker build -t rag-chatbot .    # then run the container directly
```

Heavy deps (torch, sentence-transformers, streamlit) are pulled by `pip install ".[deploy]"` — the base image stays lean. Documents and the Chroma index are mounted as volumes so they persist across container restarts.

## Cost

$0 by default: local embeddings, Gemini free tier, file-backed Chroma. Paid upgrades (OpenAI, bigger embedders) are config flags, not rewrites. Ollama is fully offline.

## v2 roadmap

- Hybrid BM25 + rerank
- Groq provider
- Multi-corpus routing
- Observability dashboard (per-query logs already include latency + retrieval time)

## License

Code: MIT. Your documents stay yours — nothing leaves your machine except the question + retrieved chunks sent to your chosen LLM provider.
