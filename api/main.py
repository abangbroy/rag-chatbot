from __future__ import annotations

import json
import logging
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.llm import RateLimitedError

log = logging.getLogger(__name__)

_UNSET = object()

INDEX_EMPTY_DETAIL = (
    "No documents indexed yet. Add files to documents/ then run: python main.py --ingest"
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(pipeline=_UNSET) -> FastAPI:
    app = FastAPI(
        title="rag-chatbot",
        description="Ask questions over your documents/ folder - answers come with citations.",
        version="0.1.0",
    )
    _default = None

    def _get_pipeline():
        nonlocal _default
        if pipeline is not _UNSET:
            return pipeline
        if _default is None:
            from rag.pipeline import build_pipeline

            _default = build_pipeline()
        return _default

    def _health_or_503(p):
        health = p.health()
        if health["status"] != "ok":
            if health["reason"] == "index_empty":
                detail = INDEX_EMPTY_DETAIL
            else:
                detail = "LLM API key missing. Run: python main.py --setup"
            raise HTTPException(status_code=503, detail=detail)
        return health

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        p = _get_pipeline()
        if p is None:
            raise HTTPException(status_code=503, detail=INDEX_EMPTY_DETAIL)
        _health_or_503(p)
        try:
            return p.ask(req.question).to_api()
        except RateLimitedError as exc:
            raise HTTPException(
                status_code=429, detail="LLM provider rate-limited the request; retry shortly."
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            request_id = uuid.uuid4().hex[:12]
            log.error(
                "{request_id: %s, error_type: %s, severity: critical}",
                request_id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=500, detail={"error": "internal_error", "request_id": request_id}
            ) from exc

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        p = _get_pipeline()
        if p is None:
            raise HTTPException(status_code=503, detail=INDEX_EMPTY_DETAIL)
        _health_or_503(p)

        def event_stream():
            try:
                for kind, payload in p.stream(req.question):
                    if kind == "meta":
                        yield f"event: meta\ndata: {json.dumps(payload)}\n\n"
                    elif kind == "token":
                        yield f"event: token\ndata: {json.dumps({'text': payload})}\n\n"
                    elif kind == "done":
                        yield f"event: done\ndata: {json.dumps(payload.to_api())}\n\n"
            except RateLimitedError as exc:
                detail = json.dumps({"code": "rate_limited", "detail": str(exc)})
                yield f"event: error\ndata: {detail}\n\n"
            except Exception as exc:  # noqa: BLE001
                request_id = uuid.uuid4().hex[:12]
                log.error(
                    "{request_id: %s, error_type: %s, severity: critical}",
                    request_id,
                    type(exc).__name__,
                )
                yield (
                    "event: error\n"
                    f"data: {json.dumps({'code': 'internal_error', 'request_id': request_id})}\n\n"
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    def health() -> dict:
        from fastapi.responses import JSONResponse

        p = _get_pipeline()
        if p is None:
            return JSONResponse(
                status_code=503, content={"status": "degraded", "reason": "index_empty"}
            )
        h = p.health()
        if h["status"] != "ok":
            return JSONResponse(
                status_code=503, content={"status": "degraded", "reason": h["reason"]}
            )
        return h

    return app


app = create_app()
