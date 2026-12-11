"""Calibrate the Task 4 dense gate, demonstrate the assistant, and publish measured evidence."""

import argparse
import json
import random
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from app import rag
from app.retrieval import CROSS_MODEL, MODEL, load_policies, ranked
from app.triage import MODEL_ID
from scripts.partD_evaluate_retrieval import ANALYSIS as TASK3_ANALYSIS, TITLE as TASK3, with_task3


REPORT = Path("reports/partD_support_assistant.md")
TITLE = "## Task 4 — Grounded answers and similarity-threshold guardrail"
ANALYSIS = "### Student threshold interpretation"
PENDING = "Pending student review of the measured gate decisions and generated answers."
PRIOR = ["## Task 1 — Prompt-engineered ticket triage", "## Task 2 — Retrieval index", TASK3]
REASONS = {
    "OOS-01": "Delivery policies cover delays and rider contact, with no advance scheduling rule.",
    "OOS-02": "The payment limit concerns cash value. No policy limits the number of dishes.",
    "OOS-03": "The address-related safety rule concerns calling before pickup, not editing a placed order.",
    "OOS-04": "Gold delivery benefits are described, but no subscription price is given.",
    "OOS-05": "The corpus contains no astronomy policy or explanation of lunar phases.",
    "OOS-06": "No policy covers geometry or polygon properties.",
    "OOS-07": "Food quality and allergy policies contain no explanation of photosynthesis.",
    "OOS-08": "No policy describes computer memory or compares RAM and ROM.",
}


def questions() -> tuple[list[dict], list[dict]]:
    golden = json.loads(Path(rag.INPUTS[1]).read_text(encoding="utf-8"))
    oos = json.loads(Path(rag.INPUTS[2]).read_text(encoding="utf-8"))
    ids = {p.doc_id for p in load_policies()}
    assert len(golden) == 16 and len(oos) == 8
    assert all(set(r) == {"question", "expected_doc_id"} and r["expected_doc_id"] in ids for r in golden)
    assert all(set(r) == {"id", "question", "domain"} for r in oos)
    assert {r["id"] for r in oos} == set(REASONS)
    assert [sum(r["domain"] == domain for r in oos) for domain in ("near", "far")] == [4, 4]
    texts = [r["question"] for r in golden + oos]
    assert all(isinstance(q, str) and q.strip() for q in texts)
    assert len({q.strip().casefold() for q in texts}) == 24
    return golden, oos


def sweep(golden: list[float], oos: list[float]) -> tuple[list[dict], float]:
    assert len(golden) == 16 and len(oos) == 8
    rows = []
    for threshold in rag.THRESHOLDS:
        allowed = sum(rag.passes_gate(score, threshold) for score in golden)
        refused = sum(not rag.passes_gate(score, threshold) for score in oos)
        correct = allowed + refused
        rows.append({"Threshold": threshold, "Golden allowed": allowed, "Golden share": allowed / 16,
                     "OOS refused": refused, "OOS share": refused / 8, "Correct": correct, "Rate": correct / 24})
    best = max(rows, key=lambda row: (row["Correct"], -row["Threshold"]))
    tied = [row["Threshold"] for row in rows if row["Correct"] == max(r["Correct"] for r in rows)]
    assert best["Threshold"] == min(tied)
    return rows, best["Threshold"]


def with_task4(original: bytes, evidence: str) -> bytes:
    headings = list(re.finditer(rb"^## [^\r\n]+", original, re.MULTILINE))
    names = [h.group().decode("utf-8") for h in headings]
    if names[:3] != PRIOR or any(names.count(h) != 1 for h in PRIOR):
        raise ValueError("Expected unique verified Task 1–3 headings in order.")
    existing = [i for i, h in enumerate(names) if re.match(r"## Task 4\b", h)]
    if existing and (existing != [3] or names[3] != TITLE):
        raise ValueError("Ambiguous Task 4 heading.")
    start = headings[3].start() if len(headings) > 3 else len(original)
    end = start
    marker = "\n\n" + ANALYSIS + "\n\n"
    interpretation = PENDING
    if existing:
        end = headings[4].start() if len(headings) > 4 else len(original)
        previous = original[start:end].decode("utf-8").replace("\r\n", "\n").rstrip("\n")
        if previous.count(marker) != 1:
            raise ValueError("Task 4 interpretation boundary changed. Review before publishing.")
        old, interpretation = previous.split(marker)
        if interpretation != PENDING and old != evidence:
            raise ValueError("Measured evidence changed. Existing student interpretation requires re-review.")
    nl = b"\r\n" if b"\r\n" in original else b"\n"
    prefix, suffix = original[:start], original[end:]
    if not prefix.endswith(nl * 2):
        prefix += nl if prefix.endswith(nl) else nl * 2
    section = (evidence + marker + interpretation).encode().replace(b"\n", nl)
    return prefix + section + nl + (nl + suffix if suffix else b"")


def calibrate() -> tuple[dict, str, str]:
    golden, oos = questions()
    collection, bm25 = rag.resources()
    examples = golden + oos
    # Keep the full dense ranking for each question, so demonstration never repeats an embedding.
    candidates = [rag.dense_candidates(r["question"], collection) for r in examples]
    scores = [hits[0].score for hits in candidates]
    rows, threshold = sweep(scores[:len(golden)], scores[len(golden):])
    chosen = next(row for row in rows if row["Threshold"] == threshold)
    config = {"selected_threshold": threshold, "retrieval_method": rag.METHOD, "embedding_model": MODEL,
              "selection_criterion": "Maximize golden allowed + OOS refused; break ties by lower threshold.",
              "golden_count": len(golden), "oos_count": len(oos), "combined_rate": chosen["Rate"],
              "combined_counts_in_threshold_order": [row["Correct"] for row in rows],
              "thresholds": list(rag.THRESHOLDS), "input_sha256": rag.fingerprints()}
    decisions, records = [], []
    for row, hits in zip(examples, candidates):
        question = row["question"]
        group = "golden" if "expected_doc_id" in row else row["domain"]
        outcome = rag.answer_from_dense(question, hits, threshold, bm25)
        allowed = rag.passes_gate(hits[0].score, threshold)
        assert outcome.generation_invoked == allowed and outcome.threshold == config["selected_threshold"]
        if allowed:
            assert len(outcome.source_ids) == 3 and outcome.raw_generation == outcome.answer
        else:
            assert outcome.refused and outcome.answer == rag.REFUSAL and outcome.raw_generation is None
            assert not outcome.source_ids and not outcome.context
        correct = allowed == (group == "golden")
        decisions.append({"Question": question, "Group": group, "Dense cosine": hits[0].score,
                          "Gate": "allow" if allowed else "refuse", "Gate correct": "yes" if correct else "no"})
        records.append({**row, "group": group, "gate_allowed": allowed, **asdict(outcome)})
    assert sum(d["Gate correct"] == "yes" for d in decisions) == chosen["Correct"]
    assert sum(r["generation_invoked"] for r in records) == chosen["Golden allowed"] + 8 - chosen["OOS refused"]
    ties = [r["Threshold"] for r in rows if r["Correct"] == chosen["Correct"]]
    summary = (f"Selected threshold {threshold:.2f}: {chosen['Golden allowed']}/16 golden allowed, "
               f"{chosen['OOS refused']}/8 OOS refused, {chosen['Correct']}/24 correct gate decisions. "
               f"Thresholds attaining the maximum count: {ties}. The lowest wins.")
    sections = [TITLE, f"Task 3 selected `{CROSS_MODEL}`. The gate first compares the maximum "
                f"normalized `{MODEL}` cosine similarity (1 − Chroma cosine distance) with the measured "
                "threshold at full precision. Equality passes. Below threshold the assistant returns "
                f"exactly `{rag.REFUSAL}` before BM25, reranking or generation.",
                "On a pass, the same dense top ten and BM25 top ten feed RRF (k=60). The cross-encoder "
                "reorders that hybrid pool. The top three complete indexed strings form the context, "
                "a project choice aligned with Hit Rate@3. Cross-encoder scores are uncalibrated and "
                "do not enter the gate.",
                f"The delimited prompt instructs cached CPU `{MODEL_ID}` to answer only from policy "
                "evidence and acknowledge missing information. Decoding is greedy with one beam and "
                f"at most {rag.MAX_NEW_TOKENS} new tokens. Only the continuation is decoded.",
                "### Fixed out-of-scope set",
                "Each JSON record has a unique id, question and domain (near or far). The questions were "
                "proposed with AI assistance before calibration and await student review. Scope was assessed "
                "against all 18 policy texts independently of similarity.",
                pd.DataFrame([{**r, "Outside corpus because": REASONS[r["id"]]} for r in oos]).to_markdown(index=False),
                "### Threshold calibration",
                "Each of the 24 dense rankings was computed once. Golden answered means permitted to "
                "proceed to generation. It does not establish a correct answer. Combined rate is "
                "(golden allowed + OOS refused)/24. Selection uses counts before rounding.",
                pd.DataFrame(rows).to_markdown(index=False, floatfmt=".8f"), summary,
                "### Question-level gate decisions",
                "Rows marked no identify incorrectly allowed or refused questions. The JSONL below retains "
                "full-precision similarities for independent reconciliation.",
                pd.DataFrame(decisions).to_markdown(index=False, floatfmt=".8f"),
                "### Actual assistant outcomes",
                "Each record includes the exact context, sources, gate, generation flag, raw output and "
                "returned answer. A recognizable model abstention has its own reason; other free-text "
                "abstentions may need manual identification. Null raw output means generation was skipped.",
                "```jsonl\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n```",
                "A low threshold can admit unsupported questions and increase hallucination risk. A high "
                "threshold can reject legitimate complaints. Similarity measures relatedness rather than "
                "answerability. In Task 3 the expected policies for questions 1 and 5 ranked eighth and sixth, "
                "outside the three-policy context. Neither a high score nor the prompt guarantees groundedness. "
                "This small synthetic calibration set provides no independent real-world validation. "
                "Answer correctness and groundedness await Task 6.",
                "Reproduce with `python -m scripts.partD_rag --check-only` and `python -m scripts.partD_rag`. "
                "The measured configuration is stored in `models/rag_threshold.json`."]
    return config, "\n\n".join(sections), pd.DataFrame(rows).to_string(index=False) + "\n" + summary


def lightweight_checks() -> None:
    questions()
    assert rag.REFUSAL == "I don't have information about that. Please contact support."
    prompt = rag.render_prompt("Price of $context?", "ZPOL-XX-01: costs $5.")
    assert "<customer_question>\nPrice of $context?\n</customer_question>" in prompt
    assert "<retrieved_context>\nZPOL-XX-01: costs $5.\n</retrieved_context>" in prompt
    assert "Answer only using the context below. If the answer is not in the context, say you do not know" in prompt
    rows, best = sweep([0.30] * 16, [0.25] * 8)
    assert rows[0]["Correct"] == 16 and rows[0]["Rate"] == 16 / 24
    assert rows[1]["Golden share"] == rows[1]["OOS share"] == rows[1]["Rate"] == 1
    assert rows[2]["Correct"] == 8 and best == 0.30
    tied, lowest = sweep([0.50] * 16, [0.10] * 8)
    assert lowest == 0.25 and all(r["Correct"] == 24 for r in tied)
    assert not rag.passes_gate(float(np.nextafter(0.30, -np.inf)), 0.30) and rag.passes_gate(0.30, 0.30)

    # Dense distances above the threshold map to similarities below it. Cross scores use a different scale.
    fake_rows = [{"Document ID": f"P{i}", "Indexed text": f"P{i}: policy {i}", "Cosine distance": 0.75,
                  "Cosine similarity": 1 - 0.75} for i in range(10)]
    with patch("app.rag.dense_query", return_value=fake_rows) as search:
        dense = rag.dense_candidates("Question", object())
        bm25 = Mock()
        bm25.query.return_value = []
        # A deliberately different order and negative cross scores check which signal controls the gate.
        reordered = ranked([(h.doc_id, h.text, -float(10 - i)) for i, h in enumerate(dense)])
        cross = Mock(return_value=reordered)
        gen = Mock(return_value="I do not know.")
        reject = rag.answer_from_dense("Question", dense, 0.30, bm25, cross, gen)
        bm25.query.assert_not_called()
        cross.assert_not_called()
        gen.assert_not_called()
        assert reject.answer == rag.REFUSAL and reject.refused and not reject.generation_invoked
        assert reject.raw_generation is None and not reject.source_ids and reject.context == ""
        allow = rag.answer_from_dense("Question", dense, 0.25, bm25, cross, gen)
        bm25.query.assert_called_once_with("Question")
        cross.assert_called_once()
        assert [h.doc_id for h in cross.call_args.args[1]] == [h.doc_id for h in dense]
        assert allow.source_ids == [h.doc_id for h in reordered[:3]] and allow.top_dense_similarity == 0.25
        assert allow.context == "\n".join(h.text for h in reordered[:3])
        gen.assert_called_once_with(rag.render_prompt("Question", allow.context))
        assert allow.raw_generation == allow.answer == "I do not know." and allow.generation_invoked
        assert allow.refusal_reason == "model_abstention" and allow.refused
        search.assert_called_once()
        with np.testing.assert_raises(RuntimeError):
            rag.answer_from_dense("Question", [], 0.25, bm25, cross, gen)

    first_two = ("\n\n".join(PRIOR[:2]) + "\n\n").encode()
    evidence3 = TASK3 + "\n\nSynthetic evidence."
    future = b"## Task 5\n\nLater content.\n"
    original = with_task3(first_two + future, evidence3)
    assert TASK3_ANALYSIS.encode() in original
    evidence4 = TITLE + "\n\nFixture."
    updated = with_task4(original, evidence4)
    assert updated.startswith(original[:-len(future)]) and updated.endswith(future)
    assert with_task3(updated, evidence3) == updated and with_task4(updated, evidence4) == updated
    changed = with_task4(updated, evidence4 + " New.")
    assert changed.startswith(original[:-len(future)]) and changed.endswith(future)
    assert changed.count(TITLE.encode()) == 1
    reviewed = updated.replace(PENDING.encode(), b"Final student interpretation.")
    assert with_task4(reviewed, evidence4) == reviewed
    with np.testing.assert_raises_regex(ValueError, "re-review"):
        with_task4(reviewed, evidence4 + " Changed.")
    with np.testing.assert_raises_regex(ValueError, "Ambiguous"):
        with_task4(updated + TITLE.encode(), evidence4)


def current_config() -> bytes | None:
    try:
        return rag.CONFIG.read_bytes()
    except FileNotFoundError:
        return None


def publish(original: bytes, previous_config: bytes | None, evidence: str, config: dict) -> None:
    updated = with_task4(original, evidence)
    assert with_task4(updated, evidence) == updated
    payload = (json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    # Serialize Task 4 publishers; also detect edits made while the model run was in progress.
    lock = REPORT.with_suffix(".task4.lock")
    with lock.open("x"):
        pass
    try:
        with TemporaryDirectory(dir=REPORT.parent) as reports, TemporaryDirectory(dir=rag.CONFIG.parent) as configs:
            report_file = Path(reports) / REPORT.name
            config_file = Path(configs) / rag.CONFIG.name
            report_file.write_bytes(updated)
            config_file.write_bytes(payload)
            if current_config() != previous_config or REPORT.read_bytes() != original:
                raise RuntimeError("Report or threshold changed during calibration. Refusing to overwrite edits.")
            if payload != previous_config:
                config_file.replace(rag.CONFIG)
            try:
                if updated != original:
                    if REPORT.read_bytes() != original:
                        raise RuntimeError("Concurrent report edit detected.")
                    report_file.replace(REPORT)
            except (OSError, RuntimeError):
                # A report publication failure must not leave the new threshold paired with the old report.
                if payload != previous_config and current_config() == payload:
                    if previous_config is None:
                        rag.CONFIG.unlink()
                    else:
                        config_file.write_bytes(previous_config)
                        config_file.replace(rag.CONFIG)
                raise
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Use fixtures only; skip models and publication.")
    args = parser.parse_args()
    lightweight_checks()
    print("Task 4 model-free checks passed.")
    if args.check_only:
        return
    original, previous_config = REPORT.read_bytes(), current_config()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    config, evidence, summary = calibrate()
    publish(original, previous_config, evidence, config)
    print(summary)
    print(f"Task 4 evidence: {REPORT.as_posix()}. Measured configuration: {rag.CONFIG.as_posix()}.")


if __name__ == "__main__":
    main()
