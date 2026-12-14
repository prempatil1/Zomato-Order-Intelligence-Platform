"""Evaluate four policy retrievers. Use --check-only for model-free verification."""

import argparse
import json
import math
import platform
import random
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from app.retrieval import (
    BM25, CROSS_MODEL, METHODS, MODEL, Hit, Policy, fuse, load_policies, open_verified_collection,
    ranked, reorder_candidates, rerank, retrieve, tokenize,
)


REPORT = Path("reports/partD_support_assistant.md")
TITLE = "## Task 3 — Retrieval strategies and measurement"
ANALYSIS = "### Student failure analyses"
PENDING = "Pending student interpretation of two distinct measured cases."
DENSE_SCORE_ATOL = Decimal("1e-6")


def expected_rank(hits: list[Hit], key: str) -> int | None:
    ids = [h.doc_id for h in hits]
    assert len(ids) == len(set(ids)) <= 10
    assert [h.rank for h in hits] == list(range(1, len(ids) + 1))
    assert hits == sorted(hits, key=lambda h: (-h.score, h.doc_id))
    return ids.index(key) + 1 if key in ids else None


def metrics(ranks: list[int | None]) -> dict:
    assert ranks and all(r is None or 1 <= r <= 10 for r in ranks)
    hits = sum(r is not None and r <= 3 for r in ranks)
    hr = Fraction(hits, len(ranks))
    mrr = sum(Fraction(1, r) for r in ranks if r is not None) / Fraction(len(ranks))
    assert 0 <= hr <= 1 and 0 <= mrr <= 1
    return {"Hits@3": hits, "Hit Rate@3": hr, "MRR": mrr, "Misses": ranks.count(None)}


def select_method(results: dict) -> str:
    # max keeps the first strategy in simplicity order when both exact fractions tie.
    return max(METHODS, key=lambda m: (results[m]["Hit Rate@3"], results[m]["MRR"]))


def _unique_keys(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate ranking JSON key")
    return obj


def _review_parts(evidence: str) -> tuple[tuple[str, list[dict], str], list[Decimal]]:
    """Separate only dense scores from the exact comparison, preserving their order."""
    # Exactly one machine block. The surrounding text includes expected IDs, metrics and winner.
    before, block, after = re.split(r"^```jsonl\n(.*?)\n```$", evidence, flags=re.M | re.S)
    lines = block.split("\n")
    if len(lines) != 16 * len(METHODS):
        raise ValueError("Expected one ranking per golden question and method")

    records, dense_scores = [], []
    questions = set()
    for i, line in enumerate(lines):
        # Preserve reported numeric precision, including at the absolute tolerance boundary.
        row = json.loads(line, object_pairs_hook=_unique_keys, parse_float=Decimal)
        if not isinstance(row, dict) or set(row) != {"question", "method", "ranking"}:
            raise ValueError("Unexpected ranking record schema")
        question, method, hits = row["question"], row["method"], row["ranking"]
        if not isinstance(question, str) or not question.strip() or method != METHODS[i % len(METHODS)]:
            raise ValueError("Invalid question or method order")
        if i % len(METHODS) == 0:
            if question in questions:
                raise ValueError("Duplicate question group")
            questions.add(question)
        elif question != records[-1]["question"]:
            raise ValueError("Inconsistent question group")

        # BM25 alone can return fewer than ten positive matches, including none.
        if not isinstance(hits, list) or len(hits) > 10 or (method != "BM25" and len(hits) != 10):
            raise ValueError("Invalid ranking length")
        seen = set()
        for position, hit in enumerate(hits, 1):
            if not isinstance(hit, dict) or set(hit) != {"rank", "doc_id", "score"}:
                raise ValueError("Unexpected ranked hit schema")
            key, rank, score = hit["doc_id"], hit["rank"], hit["score"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("Invalid or duplicate document ID")
            seen.add(key)
            if type(rank) is not int or rank != position:
                raise ValueError("Invalid rank")
            if type(score) not in (int, Decimal) or not math.isfinite(score):
                raise ValueError("Expected a finite numeric score")
            if method == "dense":
                dense_scores.append(Decimal(hit.pop("score")))
        records.append(row)
    return (before, records, after), dense_scores


def _equivalent_task3(previous: str, current: str) -> bool:
    """Allow only absolute dense-score noise, with no relative tolerance."""
    try:
        old_fixed, old_scores = _review_parts(previous)
        new_fixed, new_scores = _review_parts(current)
        return old_fixed == new_fixed and all(
            abs(old - new) <= DENSE_SCORE_ATOL
            for old, new in zip(old_scores, new_scores, strict=True)
        )
    except (ValueError, InvalidOperation, OverflowError, RecursionError):
        # Malformed or ambiguous evidence must follow the normal re-review path.
        return False


def with_task3(original: bytes, evidence: str) -> bytes:
    """Refresh pending evidence, but never rewrite an equivalent reviewed report."""
    titles = list(re.finditer(rb"^## [^\r\n]+", original, re.MULTILINE))
    names = [h.group().decode("utf-8") for h in titles]
    prior = ["## Task 1 — Prompt-engineered ticket triage", "## Task 2 — Retrieval index"]
    if names[:2] != prior or any(names.count(name) != 1 for name in prior):
        raise ValueError("Expected verified Task 1 and Task 2 sections in order.")
    positions = [i for i, name in enumerate(names) if re.match(r"## Task 3\b", name)]
    if positions and (positions != [2] or names[2] != TITLE):
        raise ValueError("Ambiguous Task 3 heading; report retained.")
    start = titles[2].start() if len(titles) > 2 else len(original)
    end = start
    analysis = PENDING
    if positions:
        end = titles[3].start() if len(titles) > 3 else len(original)
        old = original[start:end].decode("utf-8").replace("\r\n", "\n").rstrip("\n")
        marker = "\n\n" + ANALYSIS + "\n\n"
        if old.count(marker) != 1:
            raise ValueError("Task 3 analysis boundary changed; review before replacing.")
        previous_evidence, analysis = old.split(marker)
        if analysis != PENDING:
            if previous_evidence == evidence or _equivalent_task3(previous_evidence, evidence):
                return original
            raise ValueError("Task 3 evidence changed after interpretation. Existing report retained for re-review.")
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    section = (evidence + "\n\n" + ANALYSIS + "\n\n" + analysis).encode("utf-8").replace(b"\n", newline)
    tail = original[end:]
    return original[:start].rstrip(b"\r\n") + newline * 2 + section + newline + (newline + tail if tail else b"")


def failure_evidence(rows: list[dict], rankings: list[dict], corpus: dict[str, str]) -> list[str]:
    worst = [max(row[m] or 11 for m in METHODS) for row in rows]  # Used only for case selection.
    cases = [i for i, rank in enumerate(worst) if rank > 3]
    if len(cases) < 2:
        for i in sorted(range(len(rows)), key=lambda i: -worst[i]):
            if i not in cases:
                cases.append(i)
            if len(cases) == 2:
                break
    sections = ["### Evidence for failure analysis",
                "Cases include every top-three failure, supplemented by the lowest-ranked remaining "
                "questions if needed. Token overlap describes literal matches; it cannot establish causation."]
    for i in cases:
        row = rows[i]
        expected = corpus[row["expected_doc_id"]]
        query_tokens = tokenize(row["question"])
        doc_tokens = tokenize(expected)
        evidence_rows = []
        for method in METHODS:
            competitor = next((h for h in rankings[i][method] if h.doc_id != row["expected_doc_id"]), None)
            evidence_rows.append((method, row[method] or "miss", competitor.rank if competitor else "—",
                                  competitor.text if competitor else "No competing policy returned"))
        top = [m for m in METHODS if row[m] is not None and row[m] <= 3]
        sections.extend([f"#### Question {i + 1}. {row['question']}", f"Expected policy: {expected}",
                         f"Query tokens: {' '.join(query_tokens)}. Policy tokens: {' '.join(doc_tokens)}.",
                         f"Overlap: {sorted(set(query_tokens) & set(doc_tokens))}. "
                         f"Unmatched query tokens: {sorted(set(query_tokens) - set(doc_tokens))}. "
                         f"Methods retrieving the expected policy in the top three: {', '.join(top) or 'none'}.",
                         pd.DataFrame(evidence_rows, columns=["Method", "Expected rank", "Competitor rank",
                                                              "Highest-ranked competing policy"]).to_markdown(index=False)])
    return sections


def evaluate() -> tuple[str, pd.DataFrame, str]:
    policies = load_policies()
    corpus = {p.doc_id: p.indexed for p in policies}
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    assert len(golden) == 16
    questions = [row["question"] for row in golden]
    assert all(isinstance(q, str) and q.strip() for q in questions) and len(set(questions)) == 16
    assert all(row["expected_doc_id"] in corpus for row in golden)
    collection, bm25 = open_verified_collection(policies), BM25(policies)
    rows, rankings, audit = [], [], []
    for question, record in zip(questions, golden):
        lists = retrieve(question, collection, bm25)
        rankings.append(lists)
        key = record["expected_doc_id"]
        row = {"question": question, "expected_doc_id": key}
        for method in METHODS:
            hits = lists[method]
            assert all(h.text == corpus[h.doc_id] for h in hits)
            row[method] = expected_rank(hits, key)
            assert [h.rank for h in hits if h.doc_id == key] == ([] if row[method] is None else [row[method]])
            audit.append(json.dumps({"question": question, "method": method,
                                     "ranking": [{"rank": h.rank, "doc_id": h.doc_id, "score": h.score}
                                                 for h in hits]}, ensure_ascii=False))
        rows.append(row)
    assert len(rows) == 16 and len(audit) == 64
    results = {m: metrics([row[m] for row in rows]) for m in METHODS}
    for m in METHODS:
        recovered = [next((1 / h.rank for h in group[m] if h.doc_id == row["expected_doc_id"]), 0)
                     for row, group in zip(rows, rankings)]
        assert results[m]["Hits@3"] == sum(v >= 1 / 3 for v in recovered)
        assert results[m]["Misses"] == recovered.count(0)
        np.testing.assert_allclose(float(results[m]["MRR"]), sum(recovered) / 16, rtol=0, atol=1e-14)
    winner = select_method(results)
    summary = pd.DataFrame.from_dict(results, orient="index").rename_axis("Method").reset_index()
    for metric in ("Hit Rate@3", "MRR"):
        summary[metric] = summary[metric].astype(float)
    ranks = pd.DataFrame([{k: "miss" if v is None else v for k, v in row.items()} for row in rows])
    packages = ", ".join(f"{n} {version(n)}" for n in ("chromadb", "sentence-transformers", "torch", "transformers", "numpy"))
    sections = [TITLE, f"{platform.system()}, Python {platform.python_version()}, CPU; {packages}. "
                "All four methods use the complete `<doc_id>: <text>` strings. The 16 golden questions "
                "retain file order. Expected IDs are used only for scoring.",
                f"Dense uses cached `{MODEL}` with normalized query vectors against the persisted cosine "
                "collection (score = 1 − distance). BM25 tokenizes lowercase text with `[a-z0-9]+`. "
                "For each query token it sums ln(1 + (N − df + 0.5)/(df + 0.5)) × tf × (k1 + 1) / "
                "(tf + k1 × (1 − b + b × length/avgdl)). Parameters k1=1.5 and b=0.75 were fixed "
                "before evaluation. Only positive BM25 scores qualify.",
                "Hybrid takes the union of both top tens and sums 1/(60 + rank) for each list containing "
                "the document, starting at rank one. An absent entry contributes zero. "
                f"Cached CPU model `{CROSS_MODEL}` scores only the hybrid top ten as question–policy "
                "pairs. Its raw relevance scores are uncalibrated. Equal scores are ordered by policy ID.",
                ranks.to_markdown(index=False), summary.to_markdown(index=False, floatfmt=".8f"),
                f"Project selection policy: maximize Hit Rate@3, then unrounded top-ten MRR, then prefer "
                f"dense, BM25, hybrid and cross-encoder in that order. Selected **{winner}** with "
                f"{results[winner]['Hits@3']}/16 hits and MRR {float(results[winner]['MRR']):.8f}. "
                "Misses contribute zero reciprocal rank. Selection on this small synthetic set cannot "
                "establish performance on new customer questions.",
                *failure_evidence(rows, rankings, corpus), "### Ranked candidate evidence",
                "```jsonl\n" + "\n".join(audit) + "\n```",
                "Reproduce with `python -m scripts.partD_evaluate_retrieval`."]
    return "\n\n".join(sections), summary, winner


def _review_checks(prefix: bytes) -> None:
    """Exercise the reviewed-report guard without loading policies, models or the index."""
    suffix = b"## Task 4\n\nAnswers.\n\n## Task 5\n\nGuards.\n\n## Task 6\n\nScores.\n"
    hits = [{"rank": i + 1, "doc_id": f"doc-{i}", "score": 0.5 - i / 32} for i in range(10)]
    lines = [
        json.dumps({"question": f"Question {i}", "method": method,
                    "ranking": hits[:i % 11] if method == "BM25" else hits})
        for i in range(16) for method in METHODS
    ]

    def evidence(rows):
        return (TITLE + "\n\nExpected doc-0. MRR 1.0. Selected **dense**.\n\n"
                "### Ranked candidate evidence\n\n```jsonl\n" + "\n".join(rows) + "\n```\n\nReproduce.")

    baseline = evidence(lines)
    pending = with_task3(prefix + suffix, baseline)
    reviewed = pending.replace(PENDING.encode(), b"Reviewed analysis.").replace(suffix, b"\n" + suffix)
    noisy = baseline.replace('"score": 0.5', '"score": 0.5000001192092896', 1)
    boundary = baseline.replace('"score": 0.5', '"score": 0.500001', 1)
    for newline in (b"\n", b"\r\n"):
        original = reviewed.replace(b"\n", newline)
        for candidate in (baseline, noisy, boundary):
            assert with_task3(original, candidate) == original

    def reject(candidate):
        assert candidate != baseline
        with np.testing.assert_raises_regex(ValueError, "re-review"):
            with_task3(reviewed, candidate)

    # Even a tolerated dense difference must not mask a second change elsewhere.
    for old, new in (("Expected doc-0", "Expected doc-1"), ("MRR 1.0", "MRR 0.9"),
                     ("**dense**", "**hybrid**"), ("Reproduce.", "Changed.")):
        reject(noisy.replace(old, new))
    for value in ("0.5000011", "NaN", "Infinity", "-Infinity", "1e999", "true", "null", '"0.5"'):
        reject(baseline.replace('"score": 0.5', '"score": ' + value, 1))
    for old, new in (("Question 0", "Different question"), ('"dense"', '"BM25"'),
                     ('"doc-0"', '"unknown"'), ('"rank": 1', '"rank": true'),
                     ('"rank": 1', '"rank": 2'), ('"rank": 1', '"rank": 1, "extra": 0'),
                     ('"score": 0.5', '"score": 0.5, "score": 0.5'),
                     ('"method":', '"method": "dense", "method":'),
                     ('"ranking":', '"metadata": {}, "ranking":')):
        reject(baseline.replace(old, new, 1))

    # Question 1 has a nonempty BM25 list. Reject even tiny changes to any other method.
    for method in METHODS[1:]:
        index = len(METHODS) + METHODS.index(method)
        changed = lines.copy()
        changed[index] = changed[index].replace('"score": 0.5', '"score": 0.50000001', 1)
        reject(evidence(changed))
    swapped = json.loads(lines[0])
    first, second = swapped["ranking"][:2]
    first["doc_id"], second["doc_id"] = second["doc_id"], first["doc_id"]
    reject(evidence([json.dumps(swapped), *lines[1:]]))
    reject(evidence(lines[:-1]))
    reject(evidence(lines + [lines[0]]))
    reject(evidence(lines[:4] + lines[:4] + lines[8:]))
    reject(evidence(lines[4:8] + lines[:4] + lines[8:]))
    reject(evidence(["{invalid", *lines[1:]]))
    reject(evidence([lines[0], lines[1].replace("[]", json.dumps(hits[:1])), *lines[2:]]))
    reject(baseline + "\n\n```jsonl\n{}\n```")
    refreshed = with_task3(pending, noisy)
    assert refreshed == pending.replace(baseline.encode(), noisy.encode())
    assert refreshed.startswith(prefix) and refreshed.endswith(suffix)


def lightweight_checks() -> None:
    assert tokenize("ZPOL-GC-04") == ["zpol", "gc", "04"]
    policies = [Policy("ZPOL-AA-01", "alpha", "AA"), Policy("ZPOL-BB-02", "beta", "BB")]
    bm25 = BM25(policies)
    hits = bm25.query("alpha")
    assert [h.doc_id for h in hits] == ["ZPOL-AA-01"]
    # Equal lengths and tf=1 give a saturation factor of one. IDF is ln(2).
    np.testing.assert_allclose(hits[0].score, np.log(2), rtol=0, atol=1e-12)
    assert bm25.query("") == bm25.query("unknown") == []
    assert [h.doc_id for h in bm25.query("zpol")] == [p.doc_id for p in policies]
    # Lengths 6 and 4, avgdl=5, tf=2: the long document's denominator is 3.725.
    longer = BM25([Policy("ZPOL-AA-01", "alpha alpha gamma", "AA"), policies[1]])
    np.testing.assert_allclose(longer.query("alpha")[0].score, np.log(2) * 5 / 3.725, rtol=0, atol=1e-12)
    first = ranked([("A", "alpha", 2), ("B", "beta", 1)])
    second = ranked([("C", "gamma", 2), ("B", "beta", 1)])
    combined = fuse(first, second)
    assert [h.doc_id for h in combined] == ["B", "A", "C"]
    np.testing.assert_allclose([h.score for h in combined], [2/62, 1/61, 1/61], rtol=0, atol=1e-15)
    assert len(ranked([(str(i), str(i), i) for i in range(12)])) == 10
    reordered = reorder_candidates(combined, np.array([-1., 2., 2.]))
    assert [h.doc_id for h in reordered] == ["A", "C", "B"]
    assert rerank("unused", []) == [] and expected_rank(reordered, "B") == 3
    assert expected_rank(reordered, "absent") is None
    measured = metrics([1, 3, 6, None])
    assert measured == {"Hits@3": 2, "Hit Rate@3": Fraction(1, 2), "MRR": Fraction(3, 8), "Misses": 1}
    ties = {m: measured for m in METHODS}
    assert select_method(ties) == "dense"
    ties["hybrid"] = metrics([1, 2, 6, None])
    assert select_method(ties) == "hybrid"
    ties["BM25"] = metrics([3, 3, 3, None])
    assert select_method(ties) == "BM25"

    prefix = ("## Task 1 — Prompt-engineered ticket triage\n\nMeasured evidence.\n\n"
              "## Task 2 — Retrieval index\n\nIndex evidence.\n\n").encode()
    suffix = b"## Task 4\n\nLater material.\n"
    evidence = TITLE + "\n\nSynthetic rank table."
    updated = with_task3(prefix + suffix, evidence)
    assert updated.startswith(prefix) and updated.endswith(suffix)
    assert updated == with_task3(updated, evidence)
    changed = with_task3(updated, evidence + " Revised.")
    assert changed.startswith(prefix) and changed.endswith(suffix) and changed.count(TITLE.encode()) == 1
    reviewed = updated.replace(PENDING.encode(), b"Reviewed student text.")
    assert reviewed == with_task3(reviewed, evidence)
    with np.testing.assert_raises_regex(ValueError, "re-review"):
        with_task3(reviewed, evidence + " Changed.")
    with np.testing.assert_raises_regex(ValueError, "Ambiguous"):
        with_task3(updated + TITLE.encode(), evidence)
    _review_checks(prefix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Run synthetic checks without models or index.")
    args = parser.parse_args()
    lightweight_checks()
    print("Lightweight retrieval, metric, selection and publication checks passed.")
    if args.check_only:
        return
    original = REPORT.read_bytes()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    evidence, summary, winner = evaluate()
    updated = with_task3(original, evidence)
    assert with_task3(updated, evidence) == updated
    if updated != original:
        with TemporaryDirectory(dir=REPORT.parent) as directory:
            staged = Path(directory) / REPORT.name
            staged.write_bytes(updated)
            if REPORT.read_bytes() != original:
                raise RuntimeError("Report changed during evaluation. Refusing to overwrite concurrent edits.")
            staged.replace(REPORT)
    print(summary.to_string(index=False))
    print(f"Selected retriever: {winner}. Report: {REPORT.as_posix()}. Review the question-level evidence.")


if __name__ == "__main__":
    main()
