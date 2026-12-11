"""Grounded answers with a measured dense-cosine gate and the Task 3 winner."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

import torch

from app.retrieval import BM25, MODEL, Hit, dense_query, fuse, load_policies, open_verified_collection, ranked, rerank
from app.triage import load_local_model


REFUSAL = "I don't have information about that. Please contact support."
METHOD = "cross-encoder"
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
CONFIG = Path("models/rag_threshold.json")
PROMPT = Path("prompts/rag_answer.txt")
MAX_NEW_TOKENS = 128
INPUTS = ("data/help_center.json", "data/golden_set.json", "data/oos_questions.json")


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    refused: bool
    refusal_reason: str | None
    top_dense_similarity: float
    threshold: float
    retrieval_method: str | None
    source_ids: list[str]
    context: str
    generation_invoked: bool
    raw_generation: str | None


def fingerprints() -> dict[str, str]:
    """Hash JSON content independently of checkout line endings and indentation."""
    values = {}
    for name in INPUTS:
        data = json.loads(Path(name).read_text(encoding="utf-8"))
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        values[name] = hashlib.sha256(canonical.encode()).hexdigest()
    return values


def measured_threshold() -> float:
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        threshold = config["selected_threshold"]
        if (threshold not in THRESHOLDS or config["retrieval_method"] != METHOD
                or config["embedding_model"] != MODEL or config["input_sha256"] != fingerprints()
                or config["thresholds"] != list(THRESHOLDS)
                or (config["golden_count"], config["oos_count"]) != (16, 8)):
            raise ValueError("Configuration differs from the current corpus or evaluation contract.")
        counts = config["combined_counts_in_threshold_order"]
        if (not isinstance(counts, list) or len(counts) != len(THRESHOLDS)
                or any(type(n) is not int or not 0 <= n <= 24 for n in counts)
                or threshold != THRESHOLDS[counts.index(max(counts))]
                or config["combined_rate"] != max(counts) / 24):
            raise ValueError("Configuration does not reconcile with the measured sweep.")
        return threshold
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Missing, stale or invalid RAG threshold. Run python -m scripts.partD_rag") from exc


@lru_cache(maxsize=1)
def resources():
    policies = load_policies()
    return open_verified_collection(policies), BM25(policies)


def dense_candidates(question: str, collection) -> list[Hit]:
    rows = dense_query(collection, question, 10)
    if len(rows) != 10:
        raise RuntimeError("Incomplete dense results from the verified index. Generation skipped; check the index.")
    return ranked([(r["Document ID"], r["Indexed text"], r["Cosine similarity"]) for r in rows])


def passes_gate(similarity: float, threshold: float) -> bool:
    if not math.isfinite(similarity) or threshold not in THRESHOLDS:
        raise ValueError("Expected a finite dense similarity and a configured sweep threshold.")
    return similarity >= threshold


def render_prompt(question: str, context: str) -> str:
    template = Template(PROMPT.read_text(encoding="utf-8"))
    if sorted(template.get_identifiers()) != ["context", "question"]:
        raise ValueError("Expected question and context placeholders.")
    return template.substitute(question=question, context=context)


def generate(prompt: str) -> str:
    tokenizer, model = load_local_model()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to("cpu")
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS)
    raw = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                           clean_up_tokenization_spaces=False)
    if not raw.strip():
        raise RuntimeError("Qwen generated no answer text.")
    return raw


def answer_from_dense(question: str, dense: list[Hit], threshold: float, bm25: BM25,
                      reranker=rerank, generator=generate) -> AnswerResult:
    """Consume this question's cached dense ranking. A gate refusal uses no answer sources."""
    if not dense:
        raise RuntimeError("No dense candidates; cannot assess similarity or generate an answer.")
    similarity = dense[0].score  # ranked() sorts full-precision cosine similarities descending.
    if not passes_gate(similarity, threshold):
        return AnswerResult(REFUSAL, True, "below_dense_threshold", similarity, threshold,
                            None, [], "", False, None)
    hybrid = fuse(dense, bm25.query(question))
    selected = reranker(question, hybrid)[:3]
    context = "\n".join(hit.text for hit in selected)
    raw = generator(render_prompt(question, context))
    # Identify explicit abstention wording. Leave the raw answer intact for later human/judge evaluation.
    abstained = bool(re.search(r"\bI (?:do not|don't) (?:know|have (?:that |enough |the )?information)\b",
                               raw, re.IGNORECASE))
    return AnswerResult(raw, abstained, "model_abstention" if abstained else None, similarity, threshold,
                        METHOD, [h.doc_id for h in selected], context, True, raw)


def answer_details(question: str) -> AnswerResult:
    threshold = measured_threshold()
    collection, bm25 = resources()
    return answer_from_dense(question, dense_candidates(question, collection), threshold, bm25)


def answer(question: str) -> str:
    return answer_details(question).answer
