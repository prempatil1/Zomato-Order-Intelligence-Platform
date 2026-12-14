"""Build and audit the Part D retrieval index from the repository root."""

import platform
import random
import re
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from app.retrieval import (
    CHUNK_SIZE, COLLECTION, MODEL, STORE, build_collection, chunk_audit, dense_query, embed, load_policies,
)


REPORT = Path("reports/partD_support_assistant.md")
HEADING = "## Task 2 — Retrieval index"
QUESTION = "How long does a refund take if I cancel before the restaurant accepts my order?"


def with_index_section(original: bytes, section: str) -> bytes:
    """Splice only the generated Task 2 section; retain original bytes of neighbouring tasks."""
    headings = list(re.finditer(rb"^## [^\r\n]+", original, re.MULTILINE))
    task1 = "## Task 1 — Prompt-engineered ticket triage".encode()
    titles = [h.group() for h in headings]
    if not titles or titles[0] != task1 or titles.count(task1) != 1:
        raise ValueError("Expected the published Task 1 report. Refusing to replace it.")
    existing = [i for i, title in enumerate(titles) if re.match(rb"## Task 2\b", title)]
    if existing and (existing != [1] or titles[1] != HEADING.encode()):
        raise ValueError("Ambiguous Task 2 section. Existing report retained.")
    start = headings[1].start() if len(headings) > 1 else len(original)
    end = start
    if existing:
        end = headings[2].start() if len(headings) > 2 else len(original)
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    content = section.strip().encode("utf-8").replace(b"\n", newline)
    suffix = original[end:]
    return (original[:start].rstrip(b"\r\n") + newline * 2 + content + newline
            + (newline + suffix if suffix else b""))


def main() -> None:
    original = REPORT.read_bytes()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    policies = load_policies()
    audit = chunk_audit(policies)
    vectors = embed([p.indexed for p in policies])
    norms = np.linalg.norm(vectors, axis=1)
    collection = build_collection(policies, vectors)
    refunds = {p.doc_id: p.indexed for p in policies if p.category == "RF"}
    assert refunds, "Expected refund policies."
    hits = dense_query(collection, QUESTION, k=len(refunds), category="RF")
    assert len(hits) == len(refunds) and {row["Document ID"] for row in hits} == set(refunds)
    assert all(row["Indexed text"] == refunds[row["Document ID"]] for row in hits)

    packages = ("torch", "transformers", "sentence-transformers", "chromadb", "langchain-text-splitters", "numpy")
    versions = ", ".join(f"{name} {version(name)}" for name in packages)
    section = "\n\n".join([
        HEADING,
        f"Execution used cached `{MODEL}` on CPU, {platform.system()}, Python {platform.python_version()}, "
        f"with {versions}. Documents and queries share one encoder and the same normalization.",
        f"The corpus contains {len(policies)} distinct policies. Each embedded string uses "
        "`<doc_id>: <text>` so a quoted policy identifier travels with its terms. The two letters "
        "immediately after ZPOL- supply the category metadata.",
        pd.DataFrame(audit).to_markdown(index=False),
        f"Both measured maxima are below the {CHUNK_SIZE}-character limit. Recursive character splitting "
        "with zero overlap returned one unchanged chunk per policy in both representations. Smaller "
        "chunks could separate a refund condition from its time limit or its policy identifier.",
        f"Embedding shape {vectors.shape}, dimension {vectors.shape[1]}. Corpus norm range "
        f"{norms.min():.9f} to {norms.max():.9f}; maximum absolute deviation from one "
        f"{np.max(np.abs(norms - 1)):.3e}. Corpus, stored and query vectors passed finite-value "
        "and unit-norm checks (absolute tolerance 1e-6, zero relative tolerance).",
        f"Persistent collection `{COLLECTION}` in `{STORE.as_posix()}/` contains {collection.count()} "
        f"records. Configured HNSW distance: `{collection.configuration['hnsw']['space']}`. "
        "Read-back checks matched IDs, complete indexed texts, metadata and supplied embeddings.",
        f"**Filtered query:** {QUESTION}\n\n" + 'Metadata filter: `where={"category": "RF"}`.',
        pd.DataFrame(hits).to_markdown(index=False, floatfmt=".8f"),
        "Similarity equals one minus the returned cosine distance. Each similarity agreed with the "
        "direct normalized-vector dot product within 1e-5. This filtered query checks index behaviour. "
        "Task 3 evaluates retrieval relevance across all 16 golden questions.",
        "Rebuild from the repository root with `python -m scripts.partD_build_index`. The runner "
        "upserts source policies and removes obsolete IDs only in the designated collection. "
        "The local Chroma directory is Git-ignored.",
    ])
    updated = with_index_section(original, section)
    assert with_index_section(updated, section) == updated, "Index section is not idempotent."
    if updated != original:
        with TemporaryDirectory(dir=REPORT.parent) as directory:
            staged = Path(directory) / REPORT.name
            staged.write_bytes(updated)
            if REPORT.read_bytes() != original:
                raise RuntimeError("Report changed during the build. Refusing to overwrite concurrent edits.")
            staged.replace(REPORT)
    print(section)
    print(f"Task 2 index checks passed. Report: {REPORT.as_posix()}")


if __name__ == "__main__":
    main()
