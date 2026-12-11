"""Reproduce Part D Task 1 from the repository root with python -m scripts.partD_triage."""

import hashlib
import json
import platform
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
import transformers

from app.triage import LABELS, MAX_NEW_TOKENS, MODEL_ID, classify_ticket, parse_category


REPORT = Path("reports/partD_support_assistant.md")
METHODS = ("zero_shot", "few_shot")


def frozen_prompts(tickets: pd.DataFrame, sample: pd.DataFrame) -> dict[str, str]:
    """Verify the checked-in examples using first eligible CSV occurrence per category."""
    prompts = {method: Path(f"prompts/triage_{method}.txt").read_text(encoding="utf-8").strip()
               for method in METHODS}
    held_out = set(sample["text"])
    unused = tickets.loc[~tickets["text"].isin(held_out)]
    examples = unused.drop_duplicates("category").set_index("category").loc[list(LABELS)]
    assert len(examples) == examples["text"].nunique() == 6 and set(examples.index) == set(LABELS)
    assert held_out.isdisjoint(examples["text"]), "A worked example occurs in the evaluation sample."
    pairs = []
    for label, row in examples.iterrows():
        answer = json.dumps({"category": label}, separators=(",", ":"))
        pairs.append(f"Ticket: {json.dumps(row['text'], ensure_ascii=False)}\nResponse: {answer}")
    prefix = "Worked examples:\n" + "\n\n".join(pairs) + "\n\n"
    anchor = "Input ticket: {{ticket}}"
    assert prompts["zero_shot"].count(anchor) == 1
    assert prompts["few_shot"] == prompts["zero_shot"].replace(anchor, prefix + anchor)
    return prompts


def evaluate(sample: pd.DataFrame, prompt: str, method: str) -> list[dict]:
    """Keep every single-attempt response, including empty or malformed completions."""
    records = []
    for row in sample.itertuples(index=False):
        result = classify_ticket(row.text, prompt)
        records.append({"method": method, "ticket_id": int(row.ticket_id), "text": row.text,
                        "true": row.category, "prediction": result.category, "raw": result.raw})
    assert len(records) == 100
    assert [r["ticket_id"] for r in records] == sample["ticket_id"].tolist()
    return records


def summarize(records: list[dict]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Count invalid predictions by true class so they contribute to recall and accuracy."""
    matrix = pd.DataFrame(0, index=pd.Index(LABELS, name="Actual"), columns=list(LABELS))
    invalid = pd.Series(0, index=matrix.index)
    for row in records:
        label, pred = row["true"], row["prediction"]
        if pred is None:
            invalid.at[label] += 1
        else:
            matrix.at[label, pred] += 1
    per_class = []
    for label in LABELS:
        true_positive = int(matrix.at[label, label])
        predicted = int(matrix[label].sum())
        support = int(matrix.loc[label].sum() + invalid.at[label])
        assert support == sum(r["true"] == label for r in records)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        assert 0 <= precision <= 1 and 0 <= recall <= 1
        per_class.append((label, support, int(invalid.at[label]), precision, recall))
    total = len(records)
    correct = sum(r["prediction"] == r["true"] for r in records)
    bad = int(invalid.sum())
    accuracy = correct / total
    assert int(matrix.to_numpy().trace()) == correct
    assert int(matrix.to_numpy().sum()) == sum(r["prediction"] is not None for r in records) == total - bad
    assert matrix.shape == (6, 6) and total == 100 and 0 <= accuracy <= 1 and 0 <= bad / total <= 1
    assert round(accuracy * total) == correct
    overall = {"Evaluated": total, "Correct": correct, "Accuracy": accuracy, "Invalid": bad,
               "Invalid rate": bad / total}
    return overall, pd.DataFrame(per_class, columns=["Category", "Support", "Invalid", "Precision", "Recall"]), matrix


def publish_report(report: str) -> None:
    """Keep existing commentary and later sections; stop if regenerated Task 1 evidence differs."""
    if REPORT.exists():
        previous = REPORT.read_text(encoding="utf-8")
        # Compare Task 1 only. A later level-two heading starts a separate report section.
        header = "## Task 1 — Prompt-engineered ticket triage\n"
        title, separator, body = previous.partition(header)
        task = re.split(r"^## ", body, maxsplit=1, flags=re.MULTILINE)[0]
        # Exclude the human-editable subsection only for comparison, never for publication.
        task = re.sub(r"^### Impact of Few-Shot Prompting\n.*?(?=^### |\Z)", "", task,
                      count=1, flags=re.MULTILINE | re.DOTALL)
        legacy_notice = " Student interpretation is pending review of the measured outputs."
        comparable = title + separator + task.replace("correct tickets became incorrect." + legacy_notice,
                                                      "correct tickets became incorrect.", 1)
        if comparable.rstrip("\n") != report.rstrip("\n"):
            raise ValueError("Task 1 evidence or report structure changed. Existing report retained for review.")
        print(f"Verified regenerated Task 1 evidence against {REPORT.as_posix()}. Existing report retained.")
        return
    with TemporaryDirectory(dir=REPORT.parent) as directory:
        staged = Path(directory) / REPORT.name
        staged.write_text(report, encoding="utf-8")
        staged.replace(REPORT)
    print(f"Wrote {REPORT.as_posix()}.")


def main() -> None:
    torch.manual_seed(42)
    tickets = pd.read_csv("data/tickets.csv", keep_default_na=False)
    assert tickets["ticket_id"].is_unique and tickets["text"].str.strip().ne("").all()
    assert set(tickets["category"]) == set(LABELS)
    sample = tickets.sample(100, random_state=42)
    assert len(sample) == sample["ticket_id"].nunique() == 100
    prompts = frozen_prompts(tickets, sample)
    assert parse_category('{"category":"refund"}') == "refund"
    for malformed in ("", "{}", "refund", "[]", '{"category":"other"}', '{"category":null}',
                      '{"category":"refund","other":1}', '{"category":"refund","category":"refund"}',
                      '```json\n{"category":"refund"}\n```'):
        assert parse_category(malformed) is None

    all_records = {}
    summaries = {}
    details = []
    for method, prompt in prompts.items():
        print(f"Evaluating {method} on {len(sample)} tickets...", flush=True)
        records = evaluate(sample, prompt, method)
        all_records[method] = records
        overall, classes, matrix = summarize(records)
        summaries[method] = overall
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        details.extend([f"### {method.replace('_', ' ').title()}", f"Prompt string SHA-256: `{digest}`.",
                        classes.to_markdown(index=False, floatfmt=".4f"),
                        "Confusion matrix (rows are true categories, columns are predicted categories).",
                        matrix.to_markdown()])
    zero, few = (all_records[m] for m in METHODS)
    assert [r["ticket_id"] for r in zero] == [r["ticket_id"] for r in few]
    improved = sum(a["prediction"] != a["true"] and b["prediction"] == b["true"] for a, b in zip(zero, few))
    regressed = sum(a["prediction"] == a["true"] and b["prediction"] != b["true"] for a, b in zip(zero, few))
    assert improved - regressed == summaries["few_shot"]["Correct"] - summaries["zero_shot"]["Correct"]
    table = pd.DataFrame.from_dict(summaries, orient="index").rename_axis("Prompt")
    evidence = "\n".join(json.dumps(row, ensure_ascii=False) for group in all_records.values() for row in group)
    report = "\n\n".join([
        "# Part D — Support assistant", "## Task 1 — Prompt-engineered ticket triage",
        f"Cached model `{MODEL_ID}` on CPU in float32. Environment: {platform.system()}, "
        f"Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}. "
        f"Chat-template generation used greedy decoding, one beam, seed 42 and at most {MAX_NEW_TOKENS} new tokens.",
        "Reproduce from the repository root with `python -m scripts.partD_triage`.",
        f"Both prompts classified the same ordered 100 rows from {len(tickets)} synthetic tickets using "
        "`tickets.sample(100, random_state=42)`. Only the ticket text was inserted into each prompt. "
        "Both templates specified the same role, six labels and single-key JSON contract. The few-shot "
        "template added the first eligible text per category in file order. All six examples were distinct "
        "and absent by exact text from the entire evaluation sample. Both prompt strings were frozen before inference.",
        table.to_markdown(floatfmt=".4f"),
        "An invalid output counts as incorrect and as a miss for its true category. For each class, "
        "the confusion row sum plus its invalid count equals its support. Undefined precision or recall is zero.",
        *details, "### Paired comparison",
        f"With examples, {improved} previously incorrect tickets became correct and {regressed} previously "
        "correct tickets became incorrect.",
        "Repeated synthetic complaints can share wording even when their full text differs. These measurements "
        "cover one model, one sample and one fixed set of examples. Production ticket performance is untested.",
        "### Auditable responses", "```jsonl\n" + evidence + "\n```", ""
    ])
    publish_report(report)
    print(table.to_string())


if __name__ == "__main__":
    main()
