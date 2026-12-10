"""Held-out comparison of the two frozen checkout classifiers."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from scripts.partB_cancel import (
    DEFAULT_LR, FN_COST_INR, FP_COST_INR, MODEL_PATH, THRESHOLD_PATH, ThresholdSelection,
    cost_table, evaluate_binary, evaluate_threshold,
)
from src.neural import CancellationMLP, ValidationEpoch
from src.neural_checkpoint import CHECKPOINT_PATH, verify_state
from src.thresholds import DECISION_RULE


TASK21 = "## Task 21 — Classical ML versus neural-network challenger"
RECOMMENDATION = "### Student recommendation"
LIMITATIONS = "### Limitations"
PENDING = "Pending student review. Write at most 150 words covering predictive performance, interpretability and operating cost."
REVIEW_NOTE = "> **Re-review required.** The numerical evidence changed. Review your recommendation and remove this note when ready."
STATUS = "Task 21 numerical checks passed. Student recommendation review pending."
REVIEWED = "Task 21 numerical verification and recommendation review are complete. Part B Stage 3 is complete and locally verified."
REVIEW_LABEL = "<!-- recommendation reviewed -->"
WINDOWS_CHECKPOINT = "a3062c4460a3f2ec9520b35b0655d151b53f8f49a330e3d12d289bf7361bc6a3"


def fingerprint(path: Path) -> str:
    """Hash the bytes actually present on disk."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def artifact_hashes() -> dict[Path, str]:
    """Snapshot the three frozen artefacts for the before/after comparison."""
    return {path: fingerprint(path) for path in (MODEL_PATH, THRESHOLD_PATH, CHECKPOINT_PATH)}


def classical_threshold(training_digest: str, training_rows: int) -> float:
    """Check the saved OOF business contract against this training partition."""
    contract = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    expected = {
        "model": DEFAULT_LR, "threshold": 0.13, "positive_class": 1, "decision_rule": DECISION_RULE,
        "selection_source": "training out-of-fold predictions", "cv_folds": 5, "cv_seed": 42,
        "false_negative_cost_inr": FN_COST_INR, "false_positive_cost_inr": FP_COST_INR, "cost_per_orders": 1000,
        "training_orders": training_rows, "training_sha256": training_digest,
        "threshold_grid": {"start": 0.05, "end": 0.95, "step": 0.01},
        "tie_break": "highest threshold at minimum total integer cost",
    }
    for key, value in expected.items():
        assert contract[key] == value, f"Unexpected Stage 2 threshold contract field: {key}."
    return float(contract["threshold"])


@dataclass(frozen=True)
class RecordedCheckpoint:
    epoch: int
    ap: float
    loss: float
    first_ids: tuple[int, ...]
    first_logits: tuple[float, ...]


def recorded_checkpoint(report: str, hashes: dict[Path, str], training_digest: str) -> RecordedCheckpoint:
    """Read the provenance written by Task 20, including checkpoints reproduced in another environment."""
    section = report.partition("\n## Task 20 — ")[2].partition("\n" + TASK21)[0]
    assert "Task 20 checks passed." in section, "A verified Task 20 report is required for comparison."
    assert f"`data/train.csv` (SHA-256 `{training_digest}`)" in section
    assert f"`{MODEL_PATH.as_posix()}` (SHA-256 `{hashes[MODEL_PATH]}`)" in section
    published = re.search(r"Published size: \*\*([\d,]+) bytes\*\*[^\n]+published bytes: `([0-9a-f]{64})`", section)
    best = re.search(r"Best epoch \*\*(\d+)\*\* had validation AP \*\*([\d.eE+-]+)\*\*", section)
    restored = re.search(r"Restored validation BCE was ([\d.eE+-]+) and AP was ([\d.eE+-]+)\. Evaluation", section)
    if not (published and best and restored):
        raise ValueError("Task 20 checkpoint identity or validation measurements are missing from the report.")
    size = CHECKPOINT_PATH.stat().st_size
    assert size == int(published[1].replace(",", "")) and 0 < size < 25_000_000
    assert hashes[CHECKPOINT_PATH] == published[2], "Neural file differs from the recorded Task 20 checkpoint."
    assert float(best[2]) == float(restored[2]), "Task 20 selected and restored AP differ."
    table = section.partition("First five orders in validation order")[2].partition("**PASS.**")[0]
    samples = re.findall(r"^\|\s*(\d+)\s*\|\s*([\d.eE+-]+)\s*\|", table, re.MULTILINE)
    assert len(samples) == 5, "Expected Task 20's five validation logit examples."
    record = RecordedCheckpoint(int(best[1]), float(best[2]), float(restored[1]),
                                tuple(int(row[0]) for row in samples), tuple(float(row[1]) for row in samples))
    if published[2] == WINDOWS_CHECKPOINT:
        assert size == 23797 and record.epoch == 10
        np.testing.assert_allclose([record.ap, record.loss], [0.2814015490136592, 1.049496435944688],
                                   rtol=0, atol=1e-9)
    return record


def load_frozen_network(width: int, expected_digest: str) -> tuple[CancellationMLP, dict[str, torch.Tensor]]:
    """Strictly load only the verified local CPU state, retaining its independent tensors for mutation checks."""
    model = CancellationMLP(width).to(device="cpu", dtype=torch.float32)
    with CHECKPOINT_PATH.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_digest:
            raise ValueError("Neural checkpoint fingerprint changed before loading.")
        source.seek(0)
        state = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    verify_state(model.state_dict(), state)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4289
    return model, state


def validation_scores(result: ValidationEpoch, ids: pd.Index, record: RecordedCheckpoint) -> pd.Series:
    """Verify full-partition AP and weighted BCE, then reconcile the recorded logit examples."""
    assert result.rows == len(ids) == 1914 and result.batch_sizes == (256,) * 7 + (122,)
    np.testing.assert_allclose(result.average_precision, record.ap, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.loss, record.loss, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(ids[:5], record.first_ids)
    np.testing.assert_allclose(result.logits[:5, 0].numpy(), record.first_logits, rtol=0, atol=1e-6)
    return pd.Series(result.probabilities[:, 0].numpy(), index=ids, name="P(1)")


def select_validation_threshold(labels: pd.Series, probabilities: pd.Series) -> ThresholdSelection:
    """Use the Stage 2 inclusive flags and exact integer costs on internal validation orders only."""
    assert len(labels) == 1914 and labels.index.is_unique
    pd.testing.assert_index_equal(labels.index, probabilities.index)
    grid = np.arange(5, 96) / 100
    sweep = pd.DataFrame([evaluate_threshold(labels, probabilities, float(t))[0] for t in grid]).set_index("Threshold")
    np.testing.assert_array_equal(sweep.index, grid)
    assert sweep.index.is_unique and len(sweep) == 91
    assert sweep[["TN", "FP", "FN", "TP"]].sum(axis=1).eq(len(labels)).all()
    costs = sweep["Total cost INR"]
    ties = tuple(costs.index[costs == costs.min()])
    threshold = max(ties)
    assert threshold in grid and threshold == costs.iloc[::-1].idxmin()
    return ThresholdSelection(threshold, ties, sweep)


@torch.inference_mode()
def heldout_neural_scores(model: CancellationMLP, features: torch.Tensor, ids: pd.Index) -> pd.Series:
    """Score the ordered test matrix in batches and apply sigmoid once to each raw logit."""
    assert not model.training and not torch.is_grad_enabled()
    assert features.shape == (len(ids), 30) and len(ids) == 2392 and features.is_contiguous()
    assert features.device.type == "cpu" and features.dtype == torch.float32
    logits = torch.cat([model(batch) for batch in features.split(256)])
    assert logits.shape == (len(ids), 1) and torch.isfinite(logits).all() and not logits.requires_grad
    probabilities = torch.sigmoid(logits)[:, 0]
    assert torch.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    return pd.Series(probabilities.numpy(), index=ids, name="P(1)")


def heldout_metrics(labels: pd.Series, scores: pd.Series, threshold: float) -> tuple[dict, pd.DataFrame]:
    """Measure ranking AP and fixed-threshold decisions, including hand-versus-library checks."""
    row, flags = evaluate_threshold(labels, scores, threshold)
    matrix, checks = evaluate_binary(labels, flags)
    np.testing.assert_array_equal(matrix.sum(axis=1), [2235, 157])
    assert matrix.sum() == len(labels) == 2392
    row["Test AP"] = float(average_precision_score(labels, scores, pos_label=1))
    assert 0 <= row["Test AP"] <= 1
    return row, checks


def model_differences(classical: dict, neural: dict) -> tuple[pd.DataFrame, str]:
    """Calculate signed trade-offs and describe the observed leaders, including ties."""
    rows = []
    for key, label, scale in [
        ("Test AP", "Average precision", 1), ("Recall", "Recall (percentage points)", 100),
        ("Precision", "Precision (percentage points)", 100), ("FN", "Missed cancellations", 1),
        ("FP", "Unnecessary calls", 1), ("Flagged", "Total flagged", 1),
        ("Total cost INR", "Total cost (INR)", 1), ("INR per 1,000", "Cost per 1,000 (INR)", 1),
    ]:
        rows.append((label, (neural[key] - classical[key]) * scale))
    base = classical["Total cost INR"]
    relative = (neural["Total cost INR"] - base) / base * 100 if base else None
    rows.append(("Relative cost change (%)", relative))
    facts = []
    for key, description, prefer_lower in [
        ("Test AP", "higher AP", False), ("TP", "more detected cancellations", False),
        ("Total cost INR", "lower simulated cost", True),
    ]:
        delta = neural[key] - classical[key]
        if delta == 0:
            facts.append(f"The models tie on {key}.")
        else:
            neural_leads = delta < 0 if prefer_lower else delta > 0
            winner = neural if neural_leads else classical
            facts.append(f"{winner['Model']} has {description}.")
    return pd.DataFrame(rows, columns=["Metric", "Neural minus logistic"]), " ".join(facts)


def previous_recommendation(section: str) -> tuple[str, str]:
    """Recover editable student prose and its last comparison fingerprint without rewriting the prose."""
    if not section:
        return PENDING, ""
    start = "\n" + RECOMMENDATION + "\n"
    end = "\n" + LIMITATIONS + "\n"
    if section.count(start) != 1 or section.count(end) != 1 or section.index(start) >= section.index(end):
        raise ValueError("Task 21 recommendation boundaries changed. Restore the two headings to preserve the draft.")
    draft = section.partition(start)[2].partition(end)[0].strip("\n")
    marker = re.search(r"^<!-- comparison-evidence: ([0-9a-f]{64}) -->$", section, re.MULTILINE)
    return draft, marker[1] if marker else ""


def split_report(report: str) -> tuple[str, str]:
    """Separate the generated comparison from the verified Tasks 17–20."""
    boundary = "\n" + TASK21 + "\n"
    if report.count(boundary) > 1:
        raise ValueError("Duplicate Task 21 sections. Resolve the report headings before replacement.")
    earlier, _, section = report.partition(boundary)
    return earlier.rstrip("\n"), section


def pending_after_training(report: str, previous: str) -> str:
    """Retain any student draft and its evidence basis when a fresh Task 20 run replaces the checkpoint."""
    _, section = split_report(previous)
    if not section:
        return report
    draft, basis = previous_recommendation(section)
    marker = f"<!-- comparison-evidence: {basis} -->\n\n" if basis else ""
    return (report.rstrip("\n") + "\n\n" + TASK21 + "\n\n" + marker +
            "Comparison pending for the freshly trained checkpoint. Run the comparison-only command.\n\n" +
            RECOMMENDATION + "\n\n" + draft + "\n\n" + LIMITATIONS +
            "\n\nReview the evidence for this checkpoint before finalizing the recommendation.\n")


def write_report(path: Path, previous: str, updated: str) -> None:
    """Replace the report in one operation after checking for intervening student edits."""
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(updated, encoding="utf-8")
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != previous:
            raise RuntimeError("The report was edited during execution. The student's edits were preserved.")
        staged.replace(path)


def render_comparison(
    previous: str, hashes: dict[Path, str], training_digest: str, test_digest: str,
    record: RecordedCheckpoint, validated: ValidationEpoch, selection: ThresholdSelection,
    labels: pd.Series, classical: dict, neural: dict, checks: pd.DataFrame,
) -> str:
    """Render the audited metrics and keep the student's recommendation separate from generated evidence."""
    earlier, old_section = split_report(previous)
    draft, previous_basis = previous_recommendation(old_section)
    sweep = selection.sweep.reset_index()
    # Hash full-precision decision evidence so a display-rounding tie cannot hide a change.
    evidence = [classical, neural, sweep.to_dict("records"), record.epoch, validated.average_precision, validated.loss]
    basis = hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    if draft and draft != PENDING and basis != previous_basis and REVIEW_NOTE not in draft:
        draft = REVIEW_NOTE + "\n\n" + draft
    summary = pd.DataFrame([classical, neural])[[
        "Model", "Fitting orders", "Threshold", "Selection source", "Test AP", "Recall", "Precision", "F1",
        "TN", "FP", "FN", "TP", "Flagged", "Total cost INR", "INR per 1,000",
    ]]
    differences, facts = model_differences(classical, neural)
    chosen = selection.sweep.loc[selection.threshold]
    ties = ", ".join(f"{t:.2f}" for t in selection.tied_minima)
    prevalence = labels.eq(1).sum() / len(labels)
    if earlier.endswith("Task 20 checks passed. Task 21 remains pending."):
        earlier = earlier.removesuffix(" Task 21 remains pending.")
    return "\n".join([
        earlier, "", TASK21, "", f"<!-- comparison-evidence: {basis} -->", "",
        "### Evaluation protocol and artefact provenance", "",
        f"The original unimputed split contained {classical['Fitting orders']:,} training orders "
        f"(SHA-256 `{training_digest}`) and {len(labels):,} held-out orders (SHA-256 `{test_digest}`). "
        "The sets had unique, disjoint order IDs. Both frozen models scored the same test rows in file order.", "",
        "| Frozen artefact | Bytes | SHA-256 before and after scoring |", "| --- | ---: | --- |",
        *[f"| `{path.as_posix()}` | {path.stat().st_size:,} | `{digest}` |" for path, digest in hashes.items()], "",
        f"The neural checkpoint restored epoch {record.epoch} of the 30 → 64 → 32 → 1 network with "
        "4,289 trainable parameters. Logistic regression scored raw checkout fields through its saved pipeline. "
        "The neural network used the same fitted features in the same order, including stored restaurant "
        "frequencies, and applied sigmoid once to each raw logit. The logistic cutoff came directly from "
        "the saved contract selected on stratified five-fold training predictions with seed 42.", "",
        "### Validation-only neural threshold", "",
        f"The seed-42 stratified split supplied {neural['Fitting orders']:,} neural fitting orders and "
        f"{validated.rows:,} internal validation orders. The sequential validation pass reproduced "
        f"AP {validated.average_precision:.12f} and fitting-weighted BCE {validated.loss:.12f}. "
        "AP agreement used absolute tolerance 1e-8 and BCE used 1e-6 to allow floating-point and report "
        "rounding. The first five validation order IDs matched exactly and their logits agreed within 1e-6.", "",
        f"The inclusive grid produced {len(sweep)} operating points. Each missed cancellation cost INR "
        f"{FN_COST_INR} and each unnecessary confirmation call cost INR {FP_COST_INR}. Minimum integer "
        f"cost was INR {int(chosen['Total cost INR']):,}, or INR {chosen['INR per 1,000']:,.2f} per 1,000. "
        f"All minimizing thresholds were {ties}. The highest, **{selection.threshold:.2f}**, was frozen before "
        "opening the held-out file. A score equal to a model's cutoff is flagged. Cost per 1,000 equals "
        "the integer cost divided by the partition's order count and multiplied by 1,000.", "",
        cost_table(sweep), "",
        "### Held-out comparison", "",
        f"There were {int(labels.eq(1).sum()):,} cancellations and {int(labels.eq(0).sum()):,} negatives. "
        f"The no-skill AP reference was {prevalence:.10f}. AP measures the ranking of class-1 probabilities. "
        "Recall, precision, F1, confusion counts and cost use each model's frozen threshold.", "",
        summary.to_markdown(index=False, floatfmt=".10g"), "",
        "Confusion columns use actual and predicted labels in [0, 1] order. The logistic confusion cells and "
        "integer cost matched Tasks 14 and 16 exactly. Logistic AP matched its eight-decimal checkpoint within "
        "half a displayed unit. Both confusion-based costs matched the sum of individual error costs.", "",
        checks.to_markdown(index=False, floatfmt=".12g"), "",
        "### Business and predictive trade-offs", "",
        "Each difference subtracts the logistic result from the neural result. A positive cost difference "
        "means higher neural cost. Relative change uses logistic cost as its denominator.", "",
        differences.to_markdown(index=False, floatfmt=".10g"), "", facts, "",
        "False negatives are missed cancellations. False positives are unnecessary confirmation calls. "
        "Flagged orders give the total confirmation workload. The assigned INR penalties cover prediction "
        "errors. Infrastructure, maintenance, staffing expenses and inference latency remain unmeasured.", "",
        "Logistic regression adds inspectable feature contributions on the log-odds scale. Its coefficients "
        "describe associations. The nonlinear hidden layers make direct feature-level interpretation more "
        "difficult. Task 15 SHAP values explain the separate XGBoost booster. Both models need the restaurant "
        "lookup and scikit-learn preprocessing. Neural inference also requires PyTorch and the saved weights. "
        "Part E's cancellation endpoint retains the Stage 2 pipeline and JSON threshold contract.", "",
        RECOMMENDATION, "", draft, "", LIMITATIONS, "",
        "The data are synthetic. The neural model used fewer fitting orders, and weighted BCE scores may "
        "need probability calibration. The assignment requires shared Stage 2 preprocessing fitted on the "
        "entire training partition, including internal validation rows. Using that validation set for both "
        "epoch selection and threshold selection can make its cost estimate optimistic. One held-out split "
        "cannot establish general superiority. Scoring assumes rider workload is available at checkout and "
        "uses historical restaurant average preparation time. Actual operating costs may differ.", "",
        REVIEWED if REVIEW_LABEL in draft and REVIEW_NOTE not in draft else STATUS, "",
    ])
