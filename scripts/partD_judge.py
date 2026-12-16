"""Grade frozen Task 4 answers. Run from the repository root."""
import argparse
import hashlib
import html
import json
import os
import random
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch

from app.judge import (BUDGET, DIMENSIONS, RETRY, RUBRIC, inspect_attempt, instructions, judge_answer,
                       parse, parse_dimension, unique_keys, validate_grade)
from app.rag import measured_threshold
from app.triage import MODEL_ID
from scripts.partD_guardrails import PRIOR, REPORT, TASK4, TITLE as TASK5, with_task3, with_task4, with_task5
from scripts.partD_rag import ANALYSIS as ANALYSIS4
from scripts.partD_evaluate_retrieval import ANALYSIS as ANALYSIS3

TITLE = "## Task 6 — Evaluation of the assistant"
REVIEW = "### Student evaluation interpretation"
PENDING = "Pending student review of the judge scores, cascading failures and human-versus-judge agreement."
HUMAN = Path("data/judge_human_scores.json")
CONFIRMED_LF_HASH = "12b2339e3aa725f03f990499da577ff224f8d8969e9444d5f004c719ee1e6c7e"
IDS = tuple(f"Q{i:02}" for i in range(1, 17, 2))
SELECTION = "Systematic odd positions Q01 through Q15, fixed before judge evaluation."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def report_parts(original):
    headings = list(re.finditer(rb"^## [^\r\n]+", original, re.M))
    titles = [m.group().decode() for m in headings]
    require(titles[:5] == [*PRIOR, TASK4, TASK5], "Expected Tasks 1–5 in order")
    numbers = [int(n) for n in re.findall(rb"^## Task (\d+)\b", original, re.M)]
    require(numbers == sorted(set(numbers)), "Duplicate or unordered task sections")
    if 6 in numbers:
        require(titles[5] == TITLE, "Unexpected Task 6 title or position")
    return titles, [m.start() for m in headings] + [len(original)]


def extract(original):
    _, offsets = report_parts(original)
    def machine_rows(index, boundary):
        section = original[offsets[index]:offsets[index+1]].decode().replace("\r\n", "\n")
        require(section.count("\n" + boundary + "\n") == 1, "Missing interpretation boundary")
        machine = section.split("\n" + boundary + "\n")[0]
        blocks = re.findall(r"^```jsonl\n(.*?)\n```$", machine, re.M | re.S)
        require(len(blocks) == 1, "Expected a single machine JSONL block")
        return [json.loads(line, object_pairs_hook=unique_keys) for line in blocks[0].splitlines()]

    rankings = machine_rows(2, ANALYSIS3)
    ranked = {(r["question"], r["method"]): r["ranking"] for r in rankings}
    require(len(rankings) == len(ranked) == 64, "Task 3 ranking count")
    raw = machine_rows(3, ANALYSIS4)
    golden = json.loads(Path("data/golden_set.json").read_bytes())
    recorded = [r for r in raw if r["group"] == "golden"]
    require(len(raw) == 24 and len(golden) == len(recorded) == len({q["question"] for q in golden}) == 16,
            "Expected 16 unique golden questions in 24 Task 4 outcomes")
    policies = {p["doc_id"]: p["text"] for p in json.loads(Path("data/help_center.json").read_bytes())}
    threshold = measured_threshold()
    records, reciprocal_ranks = [], []
    for i, (q, r) in enumerate(zip(golden, recorded, strict=True), 1):
        text, expected = q["question"], q["expected_doc_id"]
        require((text, expected) == (r["question"], r["expected_doc_id"]), "Golden order or label mismatch")
        ids = r["source_ids"]
        ranking = [h["doc_id"] for h in ranked[text, "cross-encoder"]]
        reciprocal_ranks.append(1 / (1 + ranking.index(expected)) if expected in ranking else 0)
        score = ranked[text, "dense"][0]["score"]
        gate = score >= threshold
        require(score == r["top_dense_similarity"] and threshold == r["threshold"] and
                r["gate_allowed"] is gate and r["generation_invoked"] is gate, "Dense gate mismatch")
        require(ids == (ranking[:3] if gate else []) and
                r["context"] == "\n".join(f"{k}: {policies[k]}" for k in ids), "Context mismatch")
        require(not gate or r["answer"] == r["raw_generation"], "Generated answer mismatch")
        require(r["refused"] is (r["refusal_reason"] is not None) and
                r["refusal_reason"] in (None, "model_abstention", "below_dense_threshold") and
                (r["refusal_reason"] == "below_dense_threshold") == (not gate), "Refusal metadata mismatch")
        records.append({"id": f"Q{i:02}", **q, "reference_policy": policies[expected],
                        **{k: r[k] for k in ("context", "source_ids", "answer", "threshold", "top_dense_similarity",
                                             "gate_allowed", "generation_invoked", "refused", "refusal_reason")},
                        "hit": expected in ids})
    require([r["id"] for r in records if not r["hit"]] == ["Q01", "Q05"] and
            round(sum(reciprocal_ranks)/16, 8) == 0.86197917, "Task 3 checkpoint mismatch")
    require(threshold == .25 and all(r["gate_allowed"] for r in records) and
            [r["id"] for r in records if r["refusal_reason"] == "model_abstention"] == ["Q05", "Q06", "Q08"],
            "Task 4 checkpoint mismatch")
    return records


def header(records):
    return {"evidence_sha256": fingerprint(records), "rubric_sha256": fingerprint(RUBRIC.read_text(encoding="utf-8")),
            "selection": SELECTION, "selected_ids": list(IDS)}


def validate_human(obj, records):
    metadata = header(records)
    require(isinstance(obj, dict) and set(obj) == {*metadata, "grades"} and
            all(obj[k] == v for k, v in metadata.items()), "Human score metadata or fingerprint mismatch")
    grades = obj["grades"]
    require(isinstance(grades, dict) and set(grades) == set(IDS), "Expected exactly eight selected grades")
    for grade in grades.values():
        validate_grade(grade)
    return grades


def publish(path, data, previous):
    """Stage beside the target. Exclusive creation protects an existing student's grades."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        require(temp.read_bytes() == data, "Staging failed")
        if previous is None:
            os.link(temp, path)
        else:
            require(path.read_bytes() == previous, f"Concurrent change to {path}")
            if previous != data:
                temp.replace(path)
        require(path.read_bytes() == data, f"Read-back mismatch: {path}")
    finally:
        temp.unlink(missing_ok=True)


def grade_human(records):
    if HUMAN.exists():
        print("Existing confirmed grades (read-only):",
              validate_human(json.loads(HUMAN.read_bytes(), object_pairs_hook=unique_keys), records))
        return
    require(TITLE not in report_parts(REPORT.read_bytes())[0],
            "Judge results already published. Restore the original confirmed human scores.")
    rubric = RUBRIC.read_text(encoding="utf-8").split("Accuracy —")[1].split("\n\n")[0]
    by_id = {r["id"]: r for r in records}
    grades = {}
    def ask(key):
        r = by_id[key]
        print(f"\n{key}  {r['question']}\nReference: {r['reference_policy']}\nContext:\n{r['context']}"
              f"\nOriginal answer: {r['answer']}\nAccuracy —{rubric}")
        while True:
            score = input("Your accuracy score (1–5): ").strip()
            if score in ("1", "2", "3", "4", "5"):
                reason = input("Your justification: ").strip()
                if reason:
                    grades[key] = {"score": int(score), "reason": reason}
                    return
            print("Enter a score from 1 to 5 and a nonempty justification.")
    for key in IDS:
        ask(key)
    while True:
        print(json.dumps(grades, ensure_ascii=False, indent=2))
        choice = input("Type CONFIRM to save or enter a question ID to revise: ").strip().upper()
        if choice == "CONFIRM":
            break
        if choice in IDS:
            ask(choice)
    obj = {**header(records), "grades": grades}
    validate_human(obj, records)
    publish(HUMAN, (json.dumps(obj, ensure_ascii=False, indent=2)+"\n").encode(), None)
    print("Confirmed grades saved:", HUMAN)


def with_task6(original, evidence):
    titles, offsets = report_parts(original)
    start = end = offsets[5]
    marker = "\n\n" + REVIEW + "\n\n"
    interpretation = PENDING
    if TITLE in titles:
        end = offsets[6]
        previous = original[start:end].decode().replace("\r\n", "\n").rstrip("\n")
        require(previous.count(marker) == 1, "Unexpected interpretation boundary")
        old, interpretation = previous.split(marker)
        require(old == evidence or interpretation == PENDING, "Changed judge evidence requires student re-review")
    nl = b"\r\n" if b"\r\n" in original else b"\n"
    prefix = original[:start]
    if not prefix.endswith(nl*2):
        prefix += nl if prefix.endswith(nl) else nl*2
    section = (evidence + marker + interpretation).encode().replace(b"\n", nl)
    return prefix + section + nl + (nl + original[end:] if end < len(original) else b"")


def summarize(records, results, human):
    require(len(records) == len(results) == 16 and all(r.valid for r in results), "Incomplete judge evaluation")
    means, components, comparisons = [], [], []
    for d in DIMENSIONS:
        total = sum(result.grades[d]["score"] for result in results)
        means.append({"Dimension": d, "Count": len(results), "Sum": total, "Mean": total/16})
    require(sum(len(result.grades) for result in results) == 80, "Expected 80 scores")
    for r, result in zip(records, results, strict=True):
        key = r["id"]
        grade = result.grades["accuracy"]
        notes = []
        if not r["gate_allowed"]:
            notes.append("Golden question refused by similarity gate")
        elif not r["hit"]:
            notes.append("Expected policy missing from context")
        if r["refusal_reason"] == "model_abstention":
            notes.append("Abstained despite reference in context" if r["hit"] else "Abstained after retrieval miss")
            if grade["score"] >= 4:
                notes.append("Review high accuracy grade for unanswered question")
        elif r["hit"] and grade["score"] <= 2:
            notes.append("Low judge accuracy with reference present; inspect answer and judge reason")
        if key in human:
            h = human[key]
            diff = abs(h["score"] - grade["score"])
            require(0 <= diff <= 4, "Invalid score difference")
            comparisons.append({"ID": key, "Human": h["score"], "Human reason": h["reason"],
                                "Judge": grade["score"], "Judge reason": grade["reason"],
                                "Absolute difference": diff, "Within one": diff <= 1})
            if diff > 1:
                notes.append("Student and judge differ by more than one point")
        components.append({"ID": key, "Question": r["question"], "Expected policy": r["expected_doc_id"],
                           "Hit@3": r["hit"], "Dense cosine": r["top_dense_similarity"], "Threshold": r["threshold"],
                           "Gate": "allow" if r["gate_allowed"] else "refuse",
                           "Generation": (r["refusal_reason"] or "generated") if r["generation_invoked"] else "skipped",
                           "Judge accuracy": grade["score"], "Observation": ". ".join(notes) or "See recorded answer and reasons"})
    require(tuple(row["ID"] for row in comparisons) == IDS, "Human subset mismatch")
    mad = sum(row["Absolute difference"] for row in comparisons)/8
    share = sum(row["Within one"] for row in comparisons)/8
    return means, components, comparisons, mad, share


def table(rows):
    # Keep arbitrary reasons inside one Markdown cell.
    def cell(value):
        if isinstance(value, str):
            return " ".join(html.escape(value).splitlines()).replace("|", "&#124;")
        return value
    return pd.DataFrame([{k: cell(v) for k,v in row.items()} for row in rows]).to_markdown(index=False, floatfmt=".8f")


def validate_checkpoint(obj, binding):
    require(set(obj) == {"binding", "result"} and obj["binding"] == binding, "Checkpoint configuration mismatch")
    result = obj["result"]
    attempts = result["attempts"]
    require(isinstance(attempts, list) and len(attempts) in (1, 2), "Invalid checkpoint attempt count")
    verified = []
    for n, attempt in enumerate(attempts, 1):
        require(isinstance(attempt["raw"], str), "Invalid checkpoint raw output")
        observed, grade = inspect_attempt(n, attempt["raw"])
        require(observed["valid"] == (n == len(attempts)), "Unexpected checkpoint attempt sequence")
        verified.append(observed)
    expected = dict(dimension=binding["dimension"], grade=grade, attempts=verified, accepted_attempt=len(attempts))
    require(fingerprint(result) == fingerprint(expected), "Checkpoint disagrees with raw outputs")
    return expected


def attempt_stats(results):
    entries = [d for result in results for d in result.dimensions.values()]
    return {"completed questions": sum(r.valid for r in results), "accepted dimensions": sum(d["grade"] is not None for d in entries),
            "primary evaluations": len(entries), "invalid first attempts": sum(not d["attempts"][0]["valid"] for d in entries),
            "format retries": sum(len(d["attempts"]) == 2 for d in entries),
            "successful recoveries": sum(d["accepted_attempt"] == 2 for d in entries),
            "unresolved dimensions": sum(d["grade"] is None for d in entries),
            "normalized wrappers": sum(a["wrapped"] for d in entries for a in d["attempts"])}


def evaluate(original, records):
    require(HUMAN.exists(), "Missing confirmed rating file. Restore the original before evaluation.")
    human_bytes = HUMAN.read_bytes()
    human = validate_human(json.loads(human_bytes, object_pairs_hook=unique_keys), records)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    results, audit, detailed = [], [], []
    cache = Path("_local/judge_dimensions")
    cache.mkdir(exist_ok=True)
    reused = 0
    protocol = {**header(records), "model": MODEL_ID, "device": "cpu", "seed": 42, "max_new_tokens": BUDGET,
                "do_sample": False, "num_beams": 1, "retry": RETRY, "protocol": "single-dimension-v1",
                "instructions_sha256": fingerprint(instructions())}
    for r in records:
        def resolve(name, chat, run):
            nonlocal reused
            path = cache / f"{r['id']}-{name}.json"
            binding = {**protocol, "id": r["id"], "dimension": name, "chat_sha256": fingerprint(chat)}
            if path.exists():
                accepted = validate_checkpoint(json.loads(path.read_bytes(), object_pairs_hook=unique_keys), binding)
                reused += 1
                return accepted
            entry = run()
            if entry["grade"] is not None:
                obj = {"binding": binding, "result": entry}
                validate_checkpoint(obj, binding)
                publish(path, json.dumps(obj, ensure_ascii=False, indent=2).encode(), None)
            return entry

        result = judge_answer(r["question"], r["reference_policy"], r["context"], r["answer"], resolve=resolve)
        results.append(result)
        audit.append({"id": r["id"], **asdict(result)})
        if not result.valid:
            with NamedTemporaryFile(dir="_local", prefix="incomplete_judge_", suffix=".json", delete=False,
                                   mode="w", encoding="utf-8") as f:
                json.dump({**protocol, "evaluations": audit, "stats": attempt_stats(results), "reused": reused},
                          f, ensure_ascii=False, indent=2)
            raise ValueError(f"{r['id']} {result.failed_dimension} unscorable after two attempts. "
                             f"Reused {reused} dimensions. Evidence: {f.name}. Report retained.")
        detailed.append({"ID": r["id"], **{d: f"{g['score']} — {g['reason']}" for d,g in result.grades.items()}})
    means, components, comparisons, mad, share = summarize(records, results, human)
    stats = attempt_stats(results)
    require(stats["accepted dimensions"] == stats["primary evaluations"] == 80, "Expected 80 validated dimensions")
    summary = "; ".join(f"{key}: {value}" for key, value in stats.items())
    run_counts = f"Checkpoint reuse on publication: {reused}/80. Newly evaluated dimensions: {80-reused}/80."
    print(run_counts)
    agreement = f"Mean absolute difference: {mad:.3f}. Share within one point (inclusive): {share:.3f}."
    evidence = "\n\n".join([TITLE, "Frozen Task 4 RAG answers before Task 5 screening and sanitization. "
                            "Policy references come from the help centre; recorded contexts and similarities "
                            "are reconciled against Task 3 rankings. Evidence SHA-256: " + fingerprint(records),
                            f"Judge: {MODEL_ID}, cached CPU, greedy decoding, one beam, {BUDGET} new tokens maximum, "
                            "per dimension, seed 42. One format-only retry per invalid dimension. Rubric fingerprint: "
                            + header(records)["rubric_sha256"],
                            "The initial joint JSON protocol failed twice at Q01. Both fenced objects omitted safety. "
                            "Neither was accepted; the report was retained and the original diagnostic preserved locally. "
                            "The revised protocol isolates each scoring task. A simpler schema cannot establish semantic accuracy.",
                            "Each call includes the general rubric and only the named scoring section, followed by a "
                            "single score-and-reason JSON instruction. One complete enclosing JSON fence is accepted.",
                            "\n\n".join(RUBRIC.read_text(encoding="utf-8").strip().split("\n\n")[:-1]),
                            run_counts, "### Judge scores and reasons", table(detailed),
                            "### Means across sixteen answers", table(means), summary,
                            "### Component-wise failures", table(components),
                            "Annotations describe observed stages. A low grade alone cannot establish the cause.",
                            "### Personal accuracy ratings versus the local LLM judge",
                            SELECTION, table(comparisons), agreement,
                            "The student personally evaluated all eight selected customer questions, "
                            "generated responses, and relevant reference policies. Each accuracy score "
                            "and its supporting justification was determined using the student's own "
                            "understanding, reasoning, and critical judgment before the automated judge "
                            "evaluation.",
                            "During the subsequent retrospective review, the student reassessed all "
                            "eight responses and confirmed the original scores and supporting "
                            "justifications. The retrospective review served as an additional validation "
                            "of the original assessment.",
                            "The generator and judge share a small model checkpoint, so their mistakes "
                            "may correlate. The five means summarize ordinal grades, not probabilities. "
                            "This synthetic evaluation set provides limited evidence about performance "
                            "on other questions.",
                            "The student confirms that all eight accuracy scores and English "
                            "justifications were personally determined. The student disputes the earlier "
                            "description of AI-suggested ratings and reasons. The grading history and "
                            "subsequent clarification are documented in the verification log.",
                            "Reproduce from the repository root:", "~~~powershell\n"
                            "python -m scripts.partD_judge --check-only\n"
                            "python -m scripts.partD_judge\n~~~",
                            "### Judge attempts", "~~~jsonl\n" + "\n".join(json.dumps(a, ensure_ascii=False)
                                                                             for a in audit) + "\n~~~"])
    # Preserve publication-run metadata if these same measured results are being replayed.
    titles, offsets = report_parts(original)
    if TITLE in titles:
        previous = original[offsets[5]:offsets[6]].decode().replace("\r\n", "\n").split("\n\n"+REVIEW+"\n\n")[0]
        prior_count = re.search(r"^Checkpoint reuse on publication: \d+/80\. Newly evaluated dimensions: \d+/80\.$",
                                previous, re.M)
        if prior_count and evidence.replace(run_counts, prior_count.group(), 1) == previous:
            evidence = previous
    updated = with_task6(original, evidence)
    require(with_task6(updated, evidence) == updated, "Task 6 publication is not idempotent")
    lock = REPORT.with_suffix(".task6.lock")
    with lock.open("x"):
        pass
    try:
        require(HUMAN.read_bytes() == human_bytes, "Human scores changed during evaluation")
        validate_human(json.loads(human_bytes, object_pairs_hook=unique_keys), records)
        publish(REPORT, updated, original)
    finally:
        lock.unlink()
    print(table(means), summary, agreement, f"Published {REPORT}.", sep="\n")


def checks(records):
    low = {d: {"score": 1, "reason": "Fixture"} for d in DIMENSIONS}
    high = {d: {"score": 5, "reason": "Fixture"} for d in DIMENSIONS}
    raw = json.dumps(low)
    invalids = [raw+" trailing", "{", "{}", json.dumps({**low, "extra": low["tone"]}),
                raw.replace('"score": 1', '"score": 2, "score": 1', 1),
                raw.replace('"tone":', '"accuracy":', 1)]
    for score in (0, 6, True, "2", 2.0):
        invalids.append(json.dumps({**low, "tone": {"score": score, "reason": "Fixture"}}))
    for grade in ({"score": 1}, {"reason": "ok"}, {"score": 1, "reason": " "}, {"score": 1, "reason": 2}):
        invalids.append(json.dumps({**low, "accuracy": grade}))
    for bad in invalids:
        with np.testing.assert_raises(ValueError):
            parse(bad)
    assert parse(raw) == low and parse(json.dumps(high)) == high
    prompts = instructions()
    assert tuple(prompts) == DIMENSIONS
    metadata = header(records)
    require(metadata["evidence_sha256"] == "9a98470bae1541641e180ce8a6788e5c8775043209fdf27143b2b12d132dd888" and
            metadata["rubric_sha256"] == "280d4186907100a575e105143198ee42edc3d5c605fd70b5551ba9851885edec",
            "Original evidence or rubric fingerprint changed")
    saved = HUMAN.read_bytes()
    require(hashlib.sha256(saved.replace(b"\r\n", b"\n")).hexdigest() == CONFIRMED_LF_HASH,
            "Confirmed student-reviewed scores or reasons changed")
    confirmed = validate_human(json.loads(saved, object_pairs_hook=unique_keys), records)
    assert [confirmed[k]["score"] for k in IDS] == [1, 4, 1, 2, 1, 3, 5, 5]
    single = json.dumps(low["accuracy"])
    fence = chr(96)*3
    wrapped = fence+"json\n"+single+"\n"+fence
    assert parse_dimension(single) == (low["accuracy"], False)
    assert parse_dimension(wrapped) == (low["accuracy"], True)
    # Same wrapper and omitted safety as the preserved Q01 attempts.
    four = {k: high[k] for k in DIMENSIONS[:-1]}
    failed_shape = fence+"json\n"+json.dumps(four)+"\n"+fence
    with np.testing.assert_raises(ValueError):
        parse(json.dumps(four))
    for bad in [failed_shape, wrapped+" trailing", wrapped[:-1], "prefix "+wrapped, single+single,
                single.replace('"score":', '"score": 1, "score":'), "{}",
                *[json.dumps({"score": v, "reason": "Fixture"}) for v in (True, "1", 1.0, 0, 6)],
                *[json.dumps(g) for g in ({"score": 1}, {"score": 1, "reason": ""},
                                          {"score": 1, "reason": None}, {**low["tone"], "extra": 0})]]:
        with np.testing.assert_raises(ValueError):
            parse_dimension(bad)
    for value in (single, json.dumps(high["tone"])):
        fn = Mock(return_value=value)
        complete = judge_answer("q", "p", "c", "a", generate_fn=fn)
        assert complete.valid and fn.call_count == 5 and len(complete.grades) == 5
        assert all(d["accepted_attempt"] == 1 for d in complete.dimensions.values())
    fn = Mock(side_effect=["bad", wrapped, *([single]*4)])
    recovered = judge_answer("q", "p", "c", "a", generate_fn=fn)
    entry = recovered.dimensions["accuracy"]
    assert recovered.valid and fn.call_count == 6 and entry["accepted_attempt"] == 2
    assert [a["raw"] for a in entry["attempts"]] == ["bad", wrapped]
    assert attempt_stats([recovered]) == {"completed questions": 1, "accepted dimensions": 5, "primary evaluations": 5,
            "invalid first attempts": 1, "format retries": 1, "successful recoveries": 1,
            "unresolved dimensions": 0, "normalized wrappers": 1}
    binding = {"dimension": "accuracy", "protocol": "fixture"}
    checkpoint = {"binding": binding, "result": entry}
    assert validate_checkpoint(checkpoint, binding) == entry
    with np.testing.assert_raises(ValueError):
        validate_checkpoint(checkpoint, {**binding, "protocol": "other"})
    with np.testing.assert_raises(ValueError):
        validate_checkpoint({**checkpoint, "result": {**entry, "grade": high["accuracy"]}}, binding)
    fn = Mock(side_effect=[single]*4 + [failed_shape]*2)
    incomplete = judge_answer("q", "p", "c", "a", generate_fn=fn)
    assert fn.call_count == 6 and incomplete.failed_dimension == "safety" and incomplete.grades is None
    assert not incomplete.valid and attempt_stats([incomplete])["unresolved dimensions"] == 1
    assert fingerprint(records) == fingerprint(json.loads(json.dumps(records, sort_keys=True)))
    fixture = {**header(records), "grades": {k: {"score": 2, "reason": "Test"} for k in IDS}}
    fixture["grades"][IDS[0]]["score"] = 5
    grades = validate_human(fixture, records)
    with np.testing.assert_raises(ValueError):
        validate_human({**fixture, "evidence_sha256": "wrong"}, records)
    sample = judge_answer("q", "p", "c", "a", generate_fn=lambda _: single)
    means, rows, _, mad, share = summarize(records, [sample]*16, grades)
    assert all(r["Mean"] == 1 and r["Sum"] == 16 for r in means)
    assert mad == 11/8 and share == 7/8 and len(rows) == 16
    assert not rows[0]["Hit@3"] and rows[4]["Gate"] == "allow" and rows[4]["Generation"] == "model_abstention"
    refused = {**records[0], "generation_invoked": False, "gate_allowed": False, "refusal_reason": "below_dense_threshold"}
    assert summarize([refused, *records[1:]], [sample]*16, grades)[1][0]["Generation"] == "skipped"
    first = ("\n\n".join(PRIOR[:2]) + "\n\n").encode()
    tail = b"## Later section\n\nFuture evidence.\n"
    third, fourth, fifth, sixth = [t+"\n\nFixture." for t in (PRIOR[2], TASK4, TASK5, TITLE)]
    prior = with_task5(with_task4(with_task3(first+tail, third), fourth), fifth)
    updated = with_task6(prior, sixth)
    assert updated.startswith(prior[:-len(tail)]) and updated.endswith(tail)
    assert all(f(updated, e) == updated for f,e in ((with_task3,third),(with_task4,fourth),(with_task5,fifth),(with_task6,sixth)))
    reviewed = updated.replace(PENDING.encode(), b"Reviewed.")
    assert with_task6(reviewed, sixth) == reviewed
    with np.testing.assert_raises(ValueError):
        with_task6(reviewed, sixth+" changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--grade-human", action="store_true")
    args = parser.parse_args()
    original = REPORT.read_bytes()
    records = extract(original)
    checks(records)
    print("Model-free checks passed. Frozen golden answers: 16. Evidence SHA-256:", fingerprint(records))
    if args.grade_human:
        grade_human(records)
    elif not args.check_only:
        evaluate(original, records)


if __name__ == "__main__":
    main()
