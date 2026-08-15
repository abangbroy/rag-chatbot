# Minimal deployment image. Heavy deps (torch, sentence-transformers, streamlit)
# are pulled by the [deploy] extra; the base image stays lean.
FROM python:3.11-slim AS base

WORKDIR /app

# System deps for chromadb (sqlite3) and pypdf.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY rag ./rag
COPY api ./api
COPY evals ./evals
COPY ui ./ui
COPY config.yaml .env.example ./
COPY documents ./documents

# Install the app plus the docs + evals extras (pypdf, python-docx, bs4, ragas).
RUN pip install --no-cache-dir ".[docs,evals]"

# Default: API server on 8000. Override CMD for UI: streamlit run ui/app.py
EXPOSE 8000
ENV RAG_API_HOST=0.0.0.0

CMD ["python", "main.py", "--api"]
