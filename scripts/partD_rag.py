"""Calibrate the Task 4 dense gate, demonstrate the assistant, and publish measured evidence."""

import argparse
import json
import random
import re
from dataclasses import asdict, replace
from decimal import Decimal, InvalidOperation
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


def sweep(records: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Score actual responses using outcomes observed at the lowest sweep cutoff."""
    golden = [r for r in records if r["group"] == "golden"]
    oos = [r for r in records if r["group"] != "golden"]
    assert len(golden) == 16 and len(oos) == 8
    minimum = min(rag.THRESHOLDS)
    for r in records:
        allowed = rag.passes_gate(r["top_dense_similarity"], minimum)
        assert r["threshold"] == minimum and r["generation_invoked"] is allowed
        assert type(r["refused"]) is bool and (allowed or r["refused"])

    rows, gate_rows = [], []
    for threshold in rag.THRESHOLDS:
        admitted = [r for r in golden if rag.passes_gate(r["top_dense_similarity"], threshold)]
        blocked = [r for r in oos if not rag.passes_gate(r["top_dense_similarity"], threshold)]
        answered = sum(not r["refused"] for r in admitted)
        refused = sum(r["refused"] or not rag.passes_gate(r["top_dense_similarity"], threshold) for r in oos)
        correct = answered + refused
        rows.append({"Threshold": threshold, "Golden answered": answered, "Golden share": answered / 16,
                     "OOS refused": refused, "OOS share": refused / 8, "Correct": correct, "Rate": correct / 24})
        gate_correct = len(admitted) + len(blocked)
        gate_rows.append({"Threshold": threshold, "Golden allowed": len(admitted), "Golden share": len(admitted) / 16,
                          "OOS blocked": len(blocked), "OOS share": len(blocked) / 8,
                          "Correct": gate_correct, "Rate": gate_correct / 24})
    best = max(rows, key=lambda row: (row["Correct"], -row["Threshold"]))
    tied = [row["Threshold"] for row in rows if row["Correct"] == max(r["Correct"] for r in rows)]
    assert best["Threshold"] == min(tied)
    return rows, gate_rows, best["Threshold"]


SIMILARITY_ATOL = Decimal("1e-6")
SWEEP = tuple(Decimal(str(t)) for t in rag.THRESHOLDS)
OUTCOME_KEYS = {
    "question", "group", "gate_allowed", "answer", "refused", "refusal_reason",
    "top_dense_similarity", "threshold", "retrieval_method", "source_ids", "context",
    "generation_invoked", "raw_generation",
}


def _strict_json(data: str | bytes):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(data, object_pairs_hook=unique, parse_float=Decimal, parse_constant=invalid)


def _same_settings(saved, calibrated) -> bool:
    """Match the generated config schema too: a count of 20.0 is not a JSON integer."""
    if type(saved) is not type(calibrated):
        return False
    if isinstance(saved, dict):
        return saved.keys() == calibrated.keys() and all(
            _same_settings(saved[k], calibrated[k]) for k in saved
        )
    if isinstance(saved, list):
        return len(saved) == len(calibrated) and all(map(_same_settings, saved, calibrated))
    return saved == calibrated


def _review_parts(evidence: str) -> tuple[tuple, list[Decimal]]:
    """Validate both representations before excluding the two copies of each score."""
    before, block, after = re.split(r"^```jsonl\n(.*?)\n```$", evidence, flags=re.M | re.S)
    prefix, section = before.split("\n\n### Question-level gate decisions\n\n")
    section, outcomes = section.split("\n\n### Actual assistant outcomes\n\n")
    description, table = section.split("\n\n")
    lines = block.split("\n")
    if len(lines) != 24:
        raise ValueError("Expected 24 assistant outcomes")

    questions_seen, oos_ids = set(), set()
    fixed_lines, scores, decisions = [], [], []
    for i, line in enumerate(lines):
        row = _strict_json(line)
        golden = i < 16
        keys = OUTCOME_KEYS | ({"expected_doc_id"} if golden else {"id", "domain"})
        if not isinstance(row, dict) or set(row) != keys:
            raise ValueError("Unexpected Task 4 outcome schema")
        question, group = row["question"], row["group"]
        if not isinstance(question, str) or not question.strip() or question.strip().casefold() in questions_seen:
            raise ValueError("Missing or duplicate question")
        questions_seen.add(question.strip().casefold())
        if golden:
            if group != "golden" or not isinstance(row["expected_doc_id"], str) or not row["expected_doc_id"]:
                raise ValueError("Invalid golden record")
        else:
            if group not in ("near", "far") or row["domain"] != group or row["id"] not in REASONS:
                raise ValueError("Invalid OOS record")
            oos_ids.add(row["id"])

        score, threshold = row["top_dense_similarity"], row["threshold"]
        if type(score) not in (Decimal, int) or not -1 <= score <= 1 or threshold not in SWEEP:
            raise ValueError("Invalid cosine or threshold")
        allowed = score >= threshold
        if row["gate_allowed"] is not allowed or row["generation_invoked"] is not allowed:
            raise ValueError("Inconsistent gate decision")
        decisions.append({"Question": question, "Group": group, "Dense cosine": float(score),
                          "Gate": "allow" if allowed else "refuse",
                          "Gate correct": "yes" if allowed == golden else "no"})
        # Compare the original JSON text verbatim except for this validated number.
        fixed, count = re.subn(r'("top_dense_similarity"\s*:\s*)[-+0-9.eE]+', r'\1<score>', line)
        if count != 1:
            raise ValueError("Ambiguous score field")
        fixed_lines.append(fixed)
        scores.append(Decimal(score))

    # Re-render exactly as calibrate() does, including row order and eight-decimal rounding.
    if oos_ids != set(REASONS) or table != pd.DataFrame(decisions).to_markdown(index=False, floatfmt=".8f"):
        raise ValueError("Incomplete OOS set or inconsistent decision table")
    return (prefix, description, outcomes, fixed_lines, after), scores


def _equivalent_task4(previous: str, current: str) -> bool:
    try:
        old_fixed, old_scores = _review_parts(previous)
        new_fixed, new_scores = _review_parts(current)
        return old_fixed == new_fixed and all(
            abs(a - b) <= SIMILARITY_ATOL and all((a >= t) == (b >= t) for t in SWEEP)
            for a, b in zip(old_scores, new_scores, strict=True)
        )
    except (ValueError, TypeError, InvalidOperation, OverflowError, RecursionError):
        return False


def with_task4(original: bytes, evidence: str) -> bytes:
    return _task4_update(original, evidence)[0]


def _task4_update(original: bytes, evidence: str) -> tuple[bytes, bool]:
    """Return the publication bytes and whether the original interpretation was reviewed."""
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
        if interpretation != PENDING:
            if old == evidence or _equivalent_task4(old, evidence):
                return original, True
            raise ValueError("Measured evidence changed. Existing student interpretation requires re-review.")
    nl = b"\r\n" if b"\r\n" in original else b"\n"
    prefix, suffix = original[:start], original[end:]
    if not prefix.endswith(nl * 2):
        prefix += nl if prefix.endswith(nl) else nl * 2
    section = (evidence + marker + interpretation).encode().replace(b"\n", nl)
    return prefix + section + nl + (nl + suffix if suffix else b""), False


def calibrate() -> tuple[dict, str, str]:
    golden, oos = questions()
    collection, bm25 = rag.resources()
    examples = golden + oos
    # Keep the full dense ranking for each question, so demonstration never repeats an embedding.
    candidates = [rag.dense_candidates(r["question"], collection) for r in examples]
    minimum = min(rag.THRESHOLDS)
    minimum_outcomes = [rag.answer_from_dense(row["question"], hits, minimum, bm25)
                        for row, hits in zip(examples, candidates, strict=True)]
    rows, gate_rows, threshold = sweep([
        {"group": "golden" if "expected_doc_id" in row else row["domain"], **asdict(outcome)}
        for row, outcome in zip(examples, minimum_outcomes, strict=True)
    ])
    chosen = next(row for row in rows if row["Threshold"] == threshold)
    gate_chosen = next(row for row in gate_rows if row["Threshold"] == threshold)
    config = {"selected_threshold": threshold, "retrieval_method": rag.METHOD, "embedding_model": MODEL,
              "selection_criterion": "Maximize golden answered + OOS refused; break ties by lower threshold.",
              "golden_count": len(golden), "oos_count": len(oos), "combined_rate": chosen["Rate"],
              "combined_counts_in_threshold_order": [row["Correct"] for row in rows],
              "thresholds": list(rag.THRESHOLDS), "input_sha256": rag.fingerprints()}
    decisions, records = [], []
    for row, hits, base in zip(examples, candidates, minimum_outcomes, strict=True):
        question = row["question"]
        group = "golden" if "expected_doc_id" in row else row["domain"]
        allowed = rag.passes_gate(hits[0].score, threshold)
        # The cutoff only controls admission. Reuse the response on a pass and the refusal on an existing block.
        if allowed or not base.generation_invoked:
            outcome = replace(base, threshold=threshold)
        else:
            outcome = rag.answer_from_dense(question, hits, threshold, bm25)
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
    assert sum(d["Gate correct"] == "yes" for d in decisions) == gate_chosen["Correct"]
    assert sum(r["generation_invoked"] for r in records) == (
        gate_chosen["Golden allowed"] + len(oos) - gate_chosen["OOS blocked"]
    )
    ties = [r["Threshold"] for r in rows if r["Correct"] == chosen["Correct"]]
    non_abstaining = sum(r["group"] == "golden" and r["generation_invoked"] and not r["refused"]
                         for r in records)
    assert non_abstaining == chosen["Golden answered"]
    assert sum(r["group"] != "golden" and r["refused"] for r in records) == chosen["OOS refused"]
    summary = (f"Selected threshold {threshold:.2f}: {chosen['Golden answered']}/16 golden answered, "
               f"{chosen['OOS refused']}/8 OOS refused, {chosen['Correct']}/24 correct responses "
               f"({chosen['Rate']:.2%}). Thresholds attaining the maximum count: {ties}. The lowest wins.")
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
                "Each JSON record has a unique ID, question, and domain classification (near or far). "
                "After studying the assignment requirements and relevant policies, the student "
                "personally reviewed and validated all eight proposed questions and confirmed their "
                "suitability for the out-of-scope evaluation. All eight questions were retained "
                "unchanged before threshold calibration. Scope was assessed against all 18 policy texts "
                "independently of similarity.",
                "The student confirms that they developed the questions after studying the assignment "
                "and policies. AI helped propose and draft them before calibration.",
                pd.DataFrame([{**r, "Outside corpus because": REASONS[r["id"]]} for r in oos]).to_markdown(index=False),
                "### Threshold calibration",
                "Each of the 24 dense rankings was computed once. Generation ran once per question admitted at "
                "the minimum cutoff. Higher cutoffs reuse the same context and greedy response for admitted "
                "questions and return the gate refusal for newly blocked questions. The combined rate is "
                "(golden non-abstaining answers + OOS refusals)/24. OOS refusals include gate blocks and "
                "recognized model abstentions. Selection uses counts before rounding.",
                pd.DataFrame(rows).to_markdown(index=False, floatfmt=".8f"), summary,
                "### Gate-only diagnostic sweep",
                "This diagnostic counts golden questions admitted and OOS questions blocked by similarity alone. "
                "It preserves the original gate-based measurements.",
                pd.DataFrame(gate_rows).to_markdown(index=False, floatfmt=".8f"),
                "### Question-level gate decisions",
                "Rows marked no identify incorrectly allowed or refused questions. The JSONL below retains "
                "full-precision similarities for independent reconciliation.",
                pd.DataFrame(decisions).to_markdown(index=False, floatfmt=".8f"),
                "### Actual assistant outcomes",
                f"At the selected threshold, {non_abstaining}/{len(golden)} golden questions received "
                "non-abstaining answers. A generated answer can still contain factual errors.",
                "Each record includes the exact context, sources, gate, generation flag, raw output and "
                "returned answer. A recognizable model abstention has its own reason; other free-text "
                "abstentions may need manual identification. Null raw output means generation was skipped.",
                "```jsonl\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n```",
                "A low threshold can admit unsupported questions and increase hallucination risk. A high "
                "threshold can reject legitimate complaints. Similarity measures relatedness rather than "
                "answerability. In Task 3 the expected policies for questions 1 and 5 ranked eighth and sixth, "
                "outside the three-policy context. Neither a high score nor the prompt guarantees groundedness. "
                "This small synthetic calibration set provides no independent real-world validation. "
                "Task 6 evaluates the original golden answers for accuracy and groundedness.",
                "Reproduce with `python -m scripts.partD_rag --check-only` and `python -m scripts.partD_rag`. "
                "The measured configuration is stored in `models/rag_threshold.json`."]
    return config, "\n\n".join(sections), pd.DataFrame(rows).to_string(index=False) + "\n" + summary


def _review_checks(original: bytes) -> None:
    """Use a synthetic 16 + 8 batch, including a score exactly on every sweep boundary."""
    original += b"## Task 6\n\nFrozen scores.\n"
    scores = [0.672473669052124, 0.625, *rag.THRESHOLDS] + [0.6] * 12 + [0.1] * 4
    threshold = min(rag.THRESHOLDS)
    records = []
    for i, score in enumerate(scores):
        group = "golden" if i < 16 else "near" if i < 20 else "far"
        label = {"expected_doc_id": "A"} if i < 16 else {"id": f"OOS-{i - 15:02}", "domain": group}
        allowed = score >= threshold
        outcome = (rag.AnswerResult("Answer", False, None, score, threshold, rag.METHOD,
                                    ["A", "B", "C"], "Context", True, "Answer") if allowed else
                   rag.AnswerResult(rag.REFUSAL, True, "below_dense_threshold", score, threshold,
                                    None, [], "", False, None))
        records.append({"question": f"Question {i}", **label, "group": group,
                        "gate_allowed": allowed, **asdict(outcome)})

    rows, _, best = sweep(records)
    assert best == threshold
    config = {"selected_threshold": best, "thresholds": list(rag.THRESHOLDS),
              "combined_counts_in_threshold_order": [r["Correct"] for r in rows],
              "retrieval_method": rag.METHOD, "input_sha256": {"fixture": "abc"}}

    def render(batch):
        decisions = [{"Question": r["question"], "Group": r["group"], "Dense cosine": r["top_dense_similarity"],
                      "Gate": "allow" if r["gate_allowed"] else "refuse",
                      "Gate correct": "yes" if r["gate_allowed"] == (r["group"] == "golden") else "no"}
                     for r in batch]
        return "\n\n".join([TITLE, pd.DataFrame(rows).to_markdown(index=False, floatfmt=".8f"),
                            "Selected threshold 0.25", "### Question-level gate decisions", "Fixture.",
                            pd.DataFrame(decisions).to_markdown(index=False, floatfmt=".8f"),
                            "### Actual assistant outcomes", "Fixture.",
                            "```jsonl\n" + "\n".join(json.dumps(r) for r in batch) + "\n```", "End."])

    def changed(index, **fields):
        batch = records.copy()
        batch[index] = {**batch[index], **fields}
        return render(batch)

    baseline = render(records)
    pending = with_task4(original, baseline)
    reviewed = pending.replace(PENDING.encode(), b"Reviewed interpretation.")
    noisy = changed(0, top_dense_similarity=scores[0] + 2**-23)
    boundary = changed(1, top_dense_similarity=0.625001)
    assert "0.67247367" in baseline and "0.67247379" in noisy
    for nl in (b"\n", b"\r\n"):
        saved = reviewed.replace(b"\n", nl)
        for candidate in (baseline, noisy, boundary):
            assert with_task4(saved, candidate) == saved
    assert with_task4(pending, noisy) == pending.replace(baseline.encode(), noisy.encode())

    def reject(candidate):
        assert candidate != baseline
        with np.testing.assert_raises_regex(ValueError, "re-review"):
            with_task4(reviewed, candidate)

    reject(changed(1, top_dense_similarity=0.6250011))
    for i, cutoff in enumerate(rag.THRESHOLDS, 2):
        reject(changed(i, top_dense_similarity=cutoff - 1e-7))
    for key, value in {"answer": "Edited", "raw_generation": "Different", "source_ids": ["B", "A", "C"],
                       "context": "Edited", "refused": True, "refusal_reason": "model_abstention",
                       "gate_allowed": False, "generation_invoked": False, "threshold": 0.30,
                       "retrieval_method": "dense", "expected_doc_id": "B", "extra": 0,
                       "question": "Different question", "group": "far"}.items():
        reject(changed(0, **{key: value}))
    reject(changed(16, id="OOS-02"))
    reject(changed(16, domain="far"))
    table_row = next(line for line in noisy.splitlines() if line.startswith("| Question 0 "))
    reject(noisy.replace(table_row + "\n", ""))
    reject(noisy.replace(table_row, table_row + "\n" + table_row))
    for old, new in (("0.67247379", "0.67247378"), ("Dense cosine", "Score"),
                     ("Question 0", "Wrong row"), ("| allow", "| refuse"),
                     ("Selected threshold 0.25", "Selected threshold 0.30"),
                     ("20.00000000", "19.00000000"), ("0.83333333", "0.83333334"),
                     ('"question":', '"question": "Duplicate", "question":'),
                     ('"question":', 'invalid:')):
        altered = noisy.replace(old, new, 1)
        assert altered != noisy
        reject(altered)
    for token in ("true", "null", '"0.625"', "NaN", "Infinity", "-Infinity", "1e999"):
        reject(baseline.replace('"top_dense_similarity": 0.625', '"top_dense_similarity": ' + token))
    for batch in (records[:-1], records + records[:1], [records[0], *records[:-1]],
                  [records[1], records[0], *records[2:]]):
        reject(render(batch))
    _publication_checks(original, baseline, noisy, reviewed, config)


def _publication_checks(original, baseline, noisy, reviewed, config):
    """Exercise the real publisher only against disposable, model-free files."""
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.md"
        settings = Path(tmp) / "threshold.json"
        with patch(f"{__name__}.REPORT", report), patch.object(rag, "CONFIG", settings):
            report.write_bytes(original)
            publish(original, None, baseline, config)
            pending = report.read_bytes()
            assert pending == with_task4(original, baseline)
            publish(pending, settings.read_bytes(), noisy, config)
            assert report.read_bytes() == with_task4(pending, noisy)

            for nl in (b"\n", b"\r\n"):
                saved = reviewed.replace(b"\n", nl)
                raw = (json.dumps(config, sort_keys=True, indent=4) + "\n").encode().replace(b"\n", nl)
                report.write_bytes(saved)
                settings.write_bytes(raw)
                publish(saved, raw, noisy, config)
                counts = config["combined_counts_in_threshold_order"]
                for change in ({"selected_threshold": 0.3}, {"input_sha256": {"fixture": "changed"}},
                               {"combined_counts_in_threshold_order": [float(counts[0]), *counts[1:]]}):
                    with np.testing.assert_raises_regex(ValueError, "re-review"):
                        publish(saved, raw, baseline, {**config, **change})
                assert report.read_bytes() == saved and settings.read_bytes() == raw

            settings.write_bytes(raw + b" ")
            with np.testing.assert_raises_regex(RuntimeError, "changed during calibration"):
                publish(saved, raw, noisy, config)
            assert settings.read_bytes() == raw + b" " and report.read_bytes() == saved
            settings.write_bytes(raw)
            report.write_bytes(saved + b"Concurrent edit")
            with np.testing.assert_raises_regex(RuntimeError, "changed during calibration"):
                publish(saved, raw, noisy, config)
            assert report.read_bytes() == saved + b"Concurrent edit" and settings.read_bytes() == raw
            report.write_bytes(pending)
            replace = Path.replace

            def fail_report(path, target):
                if target == report:
                    raise OSError("Simulated report failure")
                return replace(path, target)

            with patch.object(Path, "replace", fail_report), np.testing.assert_raises_regex(OSError, "Simulated"):
                publish(pending, raw, noisy, config)
            assert report.read_bytes() == pending and settings.read_bytes() == raw
            assert not report.with_suffix(".task4.lock").exists()


def lightweight_checks() -> None:
    questions()
    assert rag.REFUSAL == "I don't have information about that. Please contact support."
    prompt = rag.render_prompt("Price of $context?", "ZPOL-XX-01: costs $5.")
    assert "<customer_question>\nPrice of $context?\n</customer_question>" in prompt
    assert "<retrieved_context>\nZPOL-XX-01: costs $5.\n</retrieved_context>" in prompt
    assert "Answer only using the context below. If the answer is not in the context, say you do not know" in prompt
    def outcome(group, score, abstained=False):
        allowed = rag.passes_gate(score, 0.25)
        return {"group": group, "top_dense_similarity": score, "threshold": 0.25,
                "generation_invoked": allowed, "refused": not allowed or abstained}

    # One admitted golden question and one admitted OOS question abstain.
    fixture = ([outcome("golden", 0.30)] * 15 + [outcome("golden", 0.30, abstained=True)]
               + [outcome("near", 0.25)] * 7 + [outcome("far", 0.25, abstained=True)])
    rows, gate_rows, best = sweep(fixture)
    assert gate_rows[0]["Golden allowed"] == 16 and rows[0]["Golden answered"] == 15
    assert gate_rows[0]["OOS blocked"] == 0 and rows[0]["OOS refused"] == 1
    assert rows[0]["Correct"] == 16 and rows[0]["Rate"] == 16 / 24
    assert rows[1]["Golden answered"] == 15 and rows[1]["OOS share"] == 1 and rows[1]["Rate"] == 23 / 24
    assert rows[2]["Correct"] == 8 and best == 0.30
    tied, _, lowest = sweep([outcome("golden", 0.50)] * 16 + [outcome("far", 0.10)] * 8)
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
    _review_checks(original)


def current_config() -> bytes | None:
    try:
        return rag.CONFIG.read_bytes()
    except FileNotFoundError:
        return None


def publish(original: bytes, previous_config: bytes | None, evidence: str, config: dict) -> None:
    updated, reviewed = _task4_update(original, evidence)
    assert with_task4(updated, evidence) == updated
    payload = (json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if reviewed:
        # Compare every saved setting with the fresh calibration, without rewriting CRLF or indentation.
        try:
            matches = previous_config is not None and _same_settings(
                _strict_json(previous_config), _strict_json(payload)
            )
        except (ValueError, InvalidOperation, RecursionError):
            matches = False
        if not matches:
            raise ValueError("Reviewed Task 4 configuration changed or missing. Both artifacts require re-review.")
        payload = previous_config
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
