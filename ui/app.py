from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag.config import load_config
from rag.pipeline import Pipeline, build_pipeline

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Chat with your documents", page_icon="📄", layout="centered")


@st.cache_resource
def get_pipeline() -> Pipeline:
    return build_pipeline(ROOT)


config = load_config(ROOT)

with st.sidebar:
    st.header("📄 Your documents")
    health = get_pipeline().health()
    if health["status"] == "ok":
        st.success(
            f"{health['indexed_documents']} documents indexed\n\n{health['indexed_chunks']} chunks"
        )
    else:
        st.warning("Nothing indexed yet - upload a file below or add files to documents/.")
    uploaded = st.file_uploader(
        "Add a document (.md, .txt; .pdf/.docx/.html with docs extra)",
        type=["md", "markdown", "txt", "pdf", "docx", "html", "htm"],
    )
    if uploaded is not None:
        target = config.documents_dir / uploaded.name
        config.documents_dir.mkdir(exist_ok=True)
        target.write_bytes(uploaded.getvalue())
        with st.spinner("Indexing..."):
            report = get_pipeline().reingest()
        if report.indexed:
            st.success(f"Indexed: {', '.join(report.indexed)}")
        for name, reason in report.skipped:
            st.warning(f"Skipped {name}: {reason}")
        if report.removed:
            st.info(f"Removed: {', '.join(report.removed)}")
        st.rerun()
    st.caption("Files live in the documents/ folder. Or drop them there manually and reload.")

st.title("Chat with your documents")
st.caption(
    "Answers cite [n] sources. If the docs don't cover it, the bot says so instead of guessing."
)

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["answer"])
        if msg.get("refusal"):
            st.info("No grounded source was found for this question.")
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**[{s['n']}]** {s['title']} — {s['section']} "
                        f"(`{s['source_file']}`)\n\n> {s['snippet']}..."
                    )

question = st.chat_input("Ask something about your documents...")
if question:
    st.session_state.history.append({"role": "user", "answer": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        # Stream tokens as they arrive, then finalize with sources.
        try:
            stream = get_pipeline().stream(question)
            answer_placeholder = st.empty()
            parts: list[str] = []
            result = None
            for kind, payload in stream:
                if kind == "meta":
                    if payload.get("refusal"):
                        answer_placeholder.info("No grounded source was found for this question.")
                elif kind == "token":
                    parts.append(payload)
                    answer_placeholder.markdown("".join(parts) + "▌")
                elif kind == "done":
                    result = payload
        except Exception as exc:  # noqa: BLE001
            st.error(
                f"Something went wrong ({type(exc).__name__}). See .logs/app.log for details."
            )
            st.stop()
        answer_placeholder.markdown("".join(parts) if parts else result.answer)
        if result and result.refusal:
            st.info("No grounded source was found for this question.")
        if result and result.sources:
            with st.expander(f"Sources ({len(result.sources)})"):
                for s in result.sources:
                    st.markdown(
                        f"**[{s['n']}]** {s['title']} — {s['section']} "
                        f"(`{s['source_file']}`)\n\n> {s['snippet']}..."
                    )
        st.session_state.history.append(
            {
                "role": "assistant",
                "answer": "".join(parts) if parts else (result.answer if result else ""),
                "refusal": bool(result and result.refusal),
                "sources": result.sources if result else [],
            }
        )
