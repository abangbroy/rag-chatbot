from __future__ import annotations

import re

CITATION_RE = re.compile(r"\[(\d+)\]")
SCORE_RE = re.compile(r"SCORE:\s*([0-9]*\.?[0-9]+)")


def citation_coverage(answer: str, n_contexts: int) -> float:
    """Fraction of [n] markers that point at a retrieved context (deterministic)."""
    markers = [int(m) for m in CITATION_RE.findall(answer)]
    if not markers:
        return 1.0
    valid = [m for m in markers if 1 <= m <= n_contexts]
    return len(valid) / len(markers)


def _parse_score(text: str) -> float | None:
    m = SCORE_RE.search(text)
    if not m:
        return None
    return max(0.0, min(1.0, float(m.group(1))))


FAITHFULNESS_PROMPT = (
    "You are a strict evaluator. Given a QUESTION, retrieved CONTEXTS and an ANSWER, "
    "score how faithfully every claim in the ANSWER follows from the CONTEXTS "
    "(1.0 = fully grounded, 0.0 = contains unsupported claims). "
    "Reply with exactly: SCORE: <number between 0.0 and 1.0>\n\n"
    "QUESTION:\n{question}\n\nCONTEXTS:\n{contexts}\n\nANSWER:\n{answer}"
)

RELEVANCY_PROMPT = (
    "You are a strict evaluator. Given a QUESTION and an ANSWER, score how relevant and "
    "on-topic the ANSWER is for the QUESTION (1.0 = directly answers it, 0.0 = irrelevant). "
    "Reply with exactly: SCORE: <number between 0.0 and 1.0>\n\n"
    "QUESTION:\n{question}\n\nANSWER:\n{answer}"
)

# Reference-grounded metric: does the answer contain the key facts from the
# human-written golden answer? We use a strict judge prompt.
GOLD_FAITHFULNESS_PROMPT = (
    "You are a strict evaluator. A QUESTION has a REFERENCE answer written by a human. "
    "An assistant produced an ANSWER using retrieved document CONTEXTS. "
    "Score how well the ANSWER covers the key claims of the REFERENCE answer "
    "(1.0 = covers all key claims, 0.0 = misses them). "
    "Reply with exactly: SCORE: <number between 0.0 and 1.0>\n\n"
    "QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}"
)


def judge_faithfulness(provider, question: str, answer: str, contexts: list[str]) -> float | None:
    if not contexts:
        return None
    try:
        text = provider.complete(
            "You are an evaluation judge. Follow the output format exactly.",
            FAITHFULNESS_PROMPT.format(
                question=question, contexts="\n---\n".join(contexts), answer=answer
            ),
        )
    except Exception:  # noqa: BLE001
        return None
    return _parse_score(text)


def judge_relevancy(provider, question: str, answer: str) -> float | None:
    try:
        text = provider.complete(
            "You are an evaluation judge. Follow the output format exactly.",
            RELEVANCY_PROMPT.format(question=question, answer=answer),
        )
    except Exception:  # noqa: BLE001
        return None
    return _parse_score(text)


def judge_gold_coverage(provider, question: str, reference: str, answer: str) -> float | None:
    """Score how well the answer covers the human-written reference answer."""
    try:
        text = provider.complete(
            "You are an evaluation judge. Follow the output format exactly.",
            GOLD_FAITHFULNESS_PROMPT.format(
                question=question, reference=reference, answer=answer
            ),
        )
    except Exception:  # noqa: BLE001
        return None
    return _parse_score(text)


def ragas_scores(
    questions: list[str], answers: list[str], contexts_list: list[list[str]]
) -> dict | None:
    """Optional ragas run (needs the [evals] extra); returns None when unavailable."""
    try:
        import datasets
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError:
        return None
    try:
        ds = datasets.Dataset.from_dict(
            {"question": questions, "answer": answers, "contexts": contexts_list}
        )
        result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
        return {k: float(v) for k, v in result.items()}
    except Exception:  # noqa: BLE001
        return None
