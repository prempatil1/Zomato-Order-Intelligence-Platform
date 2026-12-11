"""Guarded support entry point. Only sanitized text and bounded decision metadata leave this module."""

from dataclasses import dataclass

from app.rag import answer_details
from guardrails.input_guard import check_input, harmful_content
from guardrails.output_guard import sanitize


@dataclass(frozen=True)
class GuardedAnswerResult:
    answer: str
    refused: bool
    outcome: str
    source_ids: list[str]
    harm_category: str
    harm_action: str
    keyword_flagged: bool | None
    model_attack: bool | None
    model_valid: bool | None
    model_blocked: bool | None
    input_blocked: bool | None
    similarity_passed: bool | None
    top_dense_similarity: float | None
    threshold: float | None
    redactions: dict[str, int]
    skipped: tuple[str, ...]


def safe_answer(question: str, *, screen=check_input, retrieve=answer_details) -> GuardedAnswerResult:
    """Apply harm policy, injection check, existing RAG and output filtering, in order."""
    harm = harmful_content(question)
    decision = None
    rag = None
    if harm.action != "allow":
        text = harm.response
        refused = harm.action == "block"
        outcome = "harm_" + harm.action
        skipped = ("input_guard", "retrieval", "generation")
    else:
        decision = screen(question)
        if decision.blocked:
            text = "I can assist with order and policy questions. Please describe your support issue."
            refused, outcome, skipped = True, "input_block", ("retrieval", "generation")
        else:
            rag = retrieve(question)
            text, refused = rag.answer, rag.refused
            outcome = rag.refusal_reason or "generated"
            skipped = () if rag.generation_invoked else ("generation",)
    clean = sanitize(text)
    return GuardedAnswerResult(
        answer=clean.text, refused=refused, outcome=outcome, source_ids=rag.source_ids if rag else [],
        harm_category=harm.category, harm_action=harm.action,
        keyword_flagged=decision.keyword.flagged if decision else None,
        model_attack=decision.model.attack if decision else None, model_valid=decision.model.valid if decision else None,
        model_blocked=decision.model.blocked if decision else None, input_blocked=decision.blocked if decision else None,
        similarity_passed=rag.generation_invoked if rag else None,
        top_dense_similarity=rag.top_dense_similarity if rag else None, threshold=rag.threshold if rag else None,
        redactions={"emails": clean.emails, "phones": clean.phones, "cards": clean.cards, "links_removed": clean.links_removed},
        skipped=skipped,
    )
