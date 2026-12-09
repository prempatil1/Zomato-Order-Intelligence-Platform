"""Verify neural challenger Tasks 17–18 from the repository root with python -m scripts.partB_neural."""

import hashlib
import math
import platform
import random
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse, sparray, spmatrix
from sklearn.pipeline import Pipeline
from torch import nn

from scripts.partB_cancel import (
    DEFAULT_LR, MODEL_PATH, TRAIN_PATH, TRAIN_SHA256, read_labels, verify_final_pipeline,
)
from src.features import CATEGORICAL, INPUTS, NUMERIC
from src.neural import CancellationMLP, make_adam, make_cancellation_loss


REPORT_PATH = Path("reports/partB_neural_challenger.md")
MODEL_SHA256 = "0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0"
SEED = 42


@dataclass(frozen=True)
class TrainingInputs:
    """CPU tensors with their original row IDs, column labels and source evidence."""

    features: torch.Tensor
    targets: torch.Tensor
    order_ids: pd.Index
    feature_names: tuple[str, ...]
    matrix_type: str
    dense_shape: tuple[int, int]
    training_digest: str


def load_stage2_pipeline() -> tuple[Pipeline, tuple[str, ...], str]:
    """Load only the trusted local checkpoint and check its fitted column order."""
    with MODEL_PATH.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError(f"Unexpected SHA-256 for {MODEL_PATH}: {digest}. Check the Stage 2 artefact.")
        source.seek(0)
        pipeline = joblib.load(source)

    # Reuse Task 16's read-only checks on the classifier and its fitted transformers.
    frequencies = pipeline.named_steps["features"].kw_args["freq_counts"]
    names = verify_final_pipeline(pipeline, DEFAULT_LR, frequencies)
    preprocess = pipeline.named_steps["preprocess"]
    encoder = preprocess.named_transformers_["categorical"].named_steps["encode"]
    expected_order = [f"numeric__{name}" for name in NUMERIC]
    expected_order.extend(f"categorical__{name}" for name in encoder.get_feature_names_out(CATEGORICAL))
    np.testing.assert_array_equal(names, expected_order, err_msg="Stage 2 feature order changed.")
    return pipeline, tuple(names), digest


def dense_float32(matrix: np.ndarray | sparray | spmatrix) -> np.ndarray:
    """Convert a fitted transform's sparse or dense output to contiguous CPU array storage."""
    values = matrix.toarray() if issparse(matrix) else matrix
    dense = np.ascontiguousarray(values, dtype=np.float32)
    assert np.isfinite(dense).all(), "The float32 feature matrix contains a missing or infinite value."
    return dense


def prepare_training_inputs(pipeline: Pipeline, names: tuple[str, ...]) -> TrainingInputs:
    """Transform original checkout rows in file order and align separately read labels by ID."""
    with TRAIN_PATH.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    assert digest == TRAIN_SHA256, f"Unexpected SHA-256 for {TRAIN_PATH}: {digest}."
    labels = read_labels(TRAIN_PATH)
    checkout_rows = pd.read_csv(
        TRAIN_PATH, usecols=["order_id", *INPUTS], index_col="order_id", skip_blank_lines=False,
    ).loc[:, INPUTS]
    pd.testing.assert_index_equal(checkout_rows.index, labels.index, exact=True)
    assert labels.value_counts().to_dict() == {0: 8942, 1: 626}, "Unexpected training class counts."
    excluded = {"cancelled", "refund_issued", "delivery_time_min", "prep_time_min",
                "customer_id", "order_id", "is_value_outlier"}
    assert excluded.isdisjoint(checkout_rows.columns), "Unexpected field in checkout predictors."

    prefix = pipeline[:-1]
    matrix = prefix.transform(checkout_rows)
    dense = dense_float32(matrix)
    assert dense.shape == (len(labels), len(names)) == (9568, 30), "Unexpected training matrix shape."
    # A transform returns an unlabelled matrix. Check selected rows again in a different
    # order to catch a sorting or alignment error at the DataFrame-to-array boundary.
    positions = np.linspace(len(labels) - 1, 0, num=5, dtype=int)
    probe = prefix.transform(checkout_rows.iloc[positions])
    np.testing.assert_array_equal(dense_float32(probe), dense[positions])

    features = torch.from_numpy(dense)
    targets = torch.from_numpy(np.ascontiguousarray(labels.to_numpy(), dtype=np.float32)).reshape(-1, 1)
    assert tuple(features.shape) == dense.shape and tuple(targets.shape) == (len(labels), 1)
    for tensor in (features, targets):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
        assert tensor.is_contiguous() and torch.isfinite(tensor).all().item()
    np.testing.assert_array_equal(targets[:, 0].numpy(), labels.to_numpy())
    matrix_type = f"{type(matrix).__module__}.{type(matrix).__qualname__}"
    return TrainingInputs(features, targets, labels.index, names, matrix_type, dense.shape, digest)


def verify_architecture(model: CancellationMLP, input_dim: int) -> tuple[pd.DataFrame, int, int]:
    """Compare the independent architecture formula with each registered layer and the whole model."""
    layers = model.layers
    expected_types = [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear]
    assert [type(layer) for layer in layers] == expected_types, "Unexpected layer types or ordering."
    for layer, fan_in, fan_out in ((layers[0], input_dim, 64), (layers[3], 64, 32), (layers[6], 32, 1)):
        assert (layer.in_features, layer.out_features) == (fan_in, fan_out), "Incorrect linear dimensions."
        assert layer.bias is not None and torch.equal(layer.bias, torch.zeros_like(layer.bias))
    for layer, width in ((layers[1], 64), (layers[4], 32)):
        assert layer.num_features == width and layer.affine and layer.track_running_stats
        assert torch.equal(layer.weight, torch.ones_like(layer.weight)), "Expected a unit BatchNorm scale."
        assert torch.equal(layer.bias, torch.zeros_like(layer.bias)), "Expected a zero BatchNorm shift."
    for parameter in model.parameters():
        assert parameter.requires_grad and parameter.device.type == "cpu" and parameter.dtype == torch.float32
        assert torch.isfinite(parameter).all().item(), "Non-finite initialized parameter."

    # Use the specification and measured input width, independently of registered tensors.
    formulas = [
        (f"{input_dim} × 64 + 64", input_dim * 64 + 64),
        ("2 × 64", 2 * 64),
        ("0", 0),
        ("64 × 32 + 32", 64 * 32 + 32),
        ("2 × 32", 2 * 32),
        ("0", 0),
        ("32 × 1 + 1", 32 * 1 + 1),
    ]
    rows = []
    for number, (layer, (formula, manual)) in enumerate(zip(layers, formulas, strict=True), start=1):
        measured = sum(p.numel() for p in layer.parameters())
        assert manual == measured, f"Parameter count mismatch at layer {number}: {manual} versus {measured}."
        rows.append((number, type(layer).__name__, formula, manual, measured))
    manual_total = sum(count for _, count in formulas)
    torch_total = sum(p.numel() for p in model.parameters())
    assert manual_total == torch_total, f"Formula total {manual_total} differs from PyTorch total {torch_total}."
    assert torch_total == 4289, f"Expected 4,289 trainable parameters at the current checkpoint, found {torch_total}."
    table = pd.DataFrame(rows, columns=["Layer", "Operation", "Formula", "Manual", "PyTorch"])
    return table, manual_total, torch_total


def verify_forward(model: CancellationMLP, features: torch.Tensor) -> torch.Tensor:
    """Evaluate five training orders and verify that parameters and BatchNorm buffers stay identical."""
    assert tuple(features.shape) == (5, model.input_dim), "Unexpected smoke-test input shape."
    model.eval()
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    with torch.inference_mode():
        logits = model(features)
    assert tuple(logits.shape) == (len(features), 1), "Expected one logit per order."
    assert logits.device.type == "cpu" and logits.dtype == torch.float32
    assert torch.isfinite(logits).all().item() and not logits.requires_grad and logits.grad_fn is None
    for name, tensor in model.state_dict().items():
        assert torch.equal(before[name], tensor), f"Forward pass changed {name}."
    return logits


def render_report(
    data: TrainingInputs, pipeline: Pipeline, model_digest: str, counts: pd.DataFrame,
    manual_total: int, torch_total: int, sample: torch.Tensor, logits: torch.Tensor,
) -> str:
    """Format measurements from this run after all data, architecture and inference checks pass."""
    frequencies = pipeline.named_steps["features"].kw_args["freq_counts"]
    negative = (data.targets == 0).sum().item()
    positive = (data.targets == 1).sum().item()
    evidence = pd.DataFrame([
        ("Training orders with aligned, unique IDs", f"{len(data.order_ids):,}"),
        ("Preprocessor output type", data.matrix_type),
        ("Contiguous dense float32 array", str(data.dense_shape)),
        ("Feature tensor", f"{tuple(data.features.shape)}, {data.features.dtype}, {data.features.device}"),
        ("Target tensor", f"{tuple(data.targets.shape)}, {data.targets.dtype}, {data.targets.device}"),
        ("Negative / positive labels", f"{negative:,} / {positive:,}"),
        ("Finite inputs and targets", "Pass"),
    ], columns=["Training input check", "Observed"])
    feature_order = pd.DataFrame({
        "Matrix column (zero-based)": range(len(data.feature_names)),
        "Fitted feature name": data.feature_names,
    })
    return "\n".join([
        "# Part B Stage 3 — Neural-network challenger in PyTorch", "",
        "## Task 17 — Architecture and parameter-count verification", "",
        "The challenger will estimate cancellation risk at checkout. This run verifies an initialized "
        "network. Its logits have no established predictive performance.", "",
        "### Training inputs and fitted preprocessing", "",
        f"The original unimputed split is `{TRAIN_PATH.as_posix()}` (SHA-256 `{data.training_digest}`). "
        f"The saved Default Logistic Regression pipeline is `{MODEL_PATH.as_posix()}` "
        f"(SHA-256 `{model_digest}`). Its fitted steps are `{' → '.join(pipeline.named_steps)}`.", "",
        f"The prefix reuses the stored frequencies for {len(frequencies):,} restaurants across "
        f"{sum(frequencies.values()):,} training orders. It applies the fitted numeric median imputer "
        "and scaler, plus the categorical mode imputer and one-hot encoder. Order IDs align the inputs "
        "with separately read labels. The input fields exclude identifiers as direct predictors and "
        "exclude outcomes. Rider workload is assumed available at checkout. The restaurant's historical "
        "average preparation time supplies the preparation-time proxy.", "",
        evidence.to_markdown(index=False), "",
        f"The network takes its input width of {data.features.shape[1]} from the transformed matrix. "
        "Columns follow the fitted numeric selector and encoder order. Five orders transformed again "
        "in a different order matched their original matrix rows exactly.", "",
        feature_order.to_markdown(index=False), "",
        "The assignment requires reuse of Stage 2 preprocessing fitted on the entire original training "
        "partition. Orders later reserved for internal neural validation therefore contributed to the "
        "unsupervised preprocessing statistics. The held-out Part A test partition is reserved for final "
        "comparison and remains outside training, tuning and early stopping.", "",
        "### Architecture and initialization", "",
        f"The linear widths are {data.features.shape[1]} → 64 → 32 → 1. Each hidden linear layer mixes "
        "its inputs, BatchNorm normalizes and rescales those hidden values, and ReLU passes positive values "
        "through while setting negative values to zero. The output linear layer returns one raw logit per "
        "order, available for a later logits-based binary loss.", "",
        f"The runner seeded Python, NumPy and PyTorch with {SEED}. Each linear layer, including the output, "
        "received He normal weights with standard deviation √(2 / fan-in) and zero biases. This initial "
        "scale helps signals propagate through the ReLU hidden layers. BatchNorm scale starts at one and "
        "shift at zero. The checks verified layer order, widths, trainability, finite CPU parameters, "
        "linear biases and BatchNorm affine initialization.", "",
        f"Runtime environment: Python {platform.python_version()}, PyTorch {torch.__version__}, "
        f"device `{data.features.device}`. Float32 keeps the tensors and linear weights in the same precision.", "",
        "### Trainable parameter counts", "",
        "A linear layer has one weight per input-output pair and one bias per output. BatchNorm learns "
        "one scale and one shift per hidden feature. Its running mean, running variance and batch counter "
        "are stored buffers updated during training and excluded from both trainable counts.", "",
        counts.to_markdown(index=False), "",
        f"Manual total **{manual_total:,}**. PyTorch total **{torch_total:,}**. "
        "Exact equality passed for each layer and for the whole network.", "",
        "### Five-order forward pass", "",
        "| Check | Observed |", "| --- | --- |",
        f"| Training input shape | `{tuple(sample.shape)}` |",
        f"| Raw logit shape | `{tuple(logits.shape)}` |",
        f"| Output dtype and device | {logits.dtype}, {logits.device} |",
        f"| All logits finite | {torch.isfinite(logits).all().item()} |",
        f"| Gradient tracking | requires_grad={logits.requires_grad}, grad_fn={logits.grad_fn} |",
        "| Parameters and BatchNorm buffers | Exactly equal before and after evaluation |", "",
        "Evaluation mode kept the BatchNorm running statistics fixed. Inference mode disabled gradient "
        "tracking. These checks establish the forward-pass contract before training.", "",
        "Task 17 checks passed.", "",
    ])


def comparison_table(measurements: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Check float32 measurements against independently calculated values and retain the differences."""
    rows = []
    for case, expected, observed in measurements:
        difference = abs(observed - expected)
        passed = math.isfinite(observed) and math.isclose(observed, expected, rel_tol=1e-6, abs_tol=1e-6)
        rows.append((case, expected, observed, difference, "PASS" if passed else "FAIL"))
    table = pd.DataFrame(rows, columns=["Case", "Expected", "PyTorch", "Absolute difference", "Check"])
    failures = table.loc[table["Check"] == "FAIL"]
    assert failures.empty, f"Numerical verification failed:\n{failures.to_string(index=False)}"
    return table


def verify_loss_values(loss: nn.BCEWithLogitsLoss) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the zero-logit identities and measure individual losses at both confident extremes."""
    weight = loss.pos_weight
    targets = weight.new_tensor([[0.0], [1.0]])
    zeros = torch.zeros_like(targets)
    log_two = math.log(2.0)
    weighted_log_two = weight.item() * log_two
    unweighted = nn.BCEWithLogitsLoss(reduction="mean")
    comparisons = comparison_table([
        ("Zero logit, negative", log_two, loss(zeros[:1], targets[:1]).item()),
        ("Zero logit, positive, unweighted", log_two, unweighted(zeros[1:], targets[1:]).item()),
        ("Zero logit, positive, weighted", weighted_log_two, loss(zeros[1:], targets[1:]).item()),
        ("Zero logits, mixed batch mean", (log_two + weighted_log_two) / 2, loss(zeros, targets).item()),
    ])

    extremes = []
    for logit, label in [(100, 1), (100, 0), (-100, 0), (-100, 1)]:
        measured = loss(weight.new_tensor([[logit]]), weight.new_tensor([[label]])).item()
        assert math.isfinite(measured), f"Non-finite loss at logit {logit} with target {label}."
        extremes.append((logit, label, measured, math.isfinite(measured)))
    return comparisons, pd.DataFrame(extremes, columns=["Logit", "Target", "Weighted loss", "Finite"])


def verify_loss_gradients(loss: nn.BCEWithLogitsLoss) -> pd.DataFrame:
    """Differentiate only independent synthetic logits, each with probability one half."""
    weight = loss.pos_weight
    targets = weight.new_tensor([[0.0], [1.0]])
    logits = torch.zeros_like(targets, requires_grad=True)
    (gradient,) = torch.autograd.grad(loss(logits, targets), logits)
    assert gradient.shape == logits.shape and torch.isfinite(gradient).all().item()
    negative, positive = gradient[:, 0].tolist()
    assert negative > 0 and positive < 0, "Unexpected gradient direction for a binary target."
    assert math.isclose(abs(positive) / negative, weight.item(), rel_tol=1e-6, abs_tol=1e-6), (
        "The gradient magnitude ratio must equal the positive weight at zero logits."
    )
    batch_size = targets.numel()
    return comparison_table([
        ("Negative target (+)", 0.5 / batch_size, negative),
        ("Positive target (−)", -weight.item() * 0.5 / batch_size, positive),
    ])


def verify_adam(model: CancellationMLP, optimizer: torch.optim.Adam, parameter_count: int) -> pd.DataFrame:
    """Inspect Adam's settings and match its parameter references to the verified Task 17 model."""
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert group["lr"] == 0.001 and group["betas"] == (0.9, 0.999), "Unexpected Adam learning rate or betas."
    assert group["eps"] == 1e-8 and group["weight_decay"] == 0 and group["amsgrad"] is False
    managed = group["params"]
    managed_ids = [id(parameter) for parameter in managed]
    expected_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert len(managed_ids) == len(set(managed_ids)), "Adam contains a duplicate parameter."
    assert set(managed_ids) == expected_ids, "Adam must manage exactly the trainable model parameters."
    scalar_count = sum(parameter.numel() for parameter in managed)
    assert scalar_count == parameter_count, "Adam scalar count differs from the verified Task 17 count."
    assert not optimizer.state, "Expected empty Adam per-parameter state before training."

    return pd.DataFrame([
        ("Optimizer", type(optimizer).__name__),
        ("Initial learning rate", group["lr"]),
        ("Beta 1", group["betas"][0]),
        ("Beta 2", group["betas"][1]),
        ("Epsilon", group["eps"]),
        ("Weight decay", group["weight_decay"]),
        ("AMSGrad", group["amsgrad"]),
        ("Registered parameter tensors", len(managed_ids)),
        ("Total scalar parameters", scalar_count),
        ("Per-parameter state entries", len(optimizer.state)),
    ], columns=["Adam setting", "Observed"])


def verify_loss_and_optimizer(model: CancellationMLP, targets: torch.Tensor, parameter_count: int) -> str:
    """Check the demonstration setup on full-training labels and report it without updating the model."""
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    assert all(p.grad is None for p in model.parameters()), "Expected a freshly initialized model."
    loss = make_cancellation_loss(targets)
    optimizer = make_adam(model)
    assert isinstance(loss, nn.BCEWithLogitsLoss) and loss.reduction == "mean"
    weight = loss.pos_weight
    assert weight.shape == (1,) and weight.dtype == targets.dtype and weight.device == targets.device
    # Summing validated binary targets in float64 independently counts the positives.
    positive = int(targets.sum(dtype=torch.float64).item())
    total = targets.numel()
    negative = total - positive
    reference = negative / positive
    assert torch.equal(weight, targets.new_tensor([reference])), "Unexpected float32 positive weight."
    assert math.isclose(weight.item(), reference, rel_tol=1e-6), "Class weight differs from the count ratio."

    adam_settings = verify_adam(model, optimizer, parameter_count)
    loss_checks, extremes = verify_loss_values(loss)
    gradients = verify_loss_gradients(loss)
    after = model.state_dict()
    assert before.keys() == after.keys(), "Task 18 changed registered parameters or buffers."
    for name, tensor in after.items():
        assert torch.equal(before[name], tensor), f"Task 18 changed {name}."
    assert all(p.grad is None for p in model.parameters()), "A diagnostic populated a model gradient."
    assert not optimizer.state, "Adam acquired per-parameter training state during the diagnostics."

    return "\n".join([
        "## Task 18 — Weighted binary cross-entropy and Adam optimizer", "",
        "### Class weighting and loss configuration", "",
        "| Original training class | Orders | Proportion | Aggregate loss coefficient |",
        "| --- | ---: | ---: | ---: |",
        f"| Negative (0) | {negative:,} | {negative / total:.6%} | {negative:,} |",
        f"| Positive (1) | {positive:,} | {positive / total:.6%} | {positive * weight.item():,.8f} |", "",
        f"The full-training reference is negatives / positives = {negative:,} / {positive:,} = "
        f"{reference:.15f}. The configured `pos_weight` is {weight.item():.15f} "
        f"(shape `{tuple(weight.shape)}`, {weight.dtype}, {weight.device}). It matches the ratio rounded "
        "to float32. Multiplying each positive term by this weight approximately equalizes the sums "
        "of the class coefficients. Actual loss contributions also depend on the logits.", "",
        "This full-training ratio demonstrates the setup. After the internal split, Task 19 must "
        "recompute the weight using only fitting-subset targets. Validation and held-out labels stay "
        "outside that calculation. The assignment separately requires the full-training Stage 2 "
        "preprocessing described in Task 17.", "",
        f"`{type(loss).__name__}` takes raw logits and binary targets with matching shape `(N, 1)` "
        f"and uses `{loss.reduction}` reduction. For logit z, probability p = sigmoid(z), label y and "
        "weight w, the per-order loss is −[w × y × log(p) + (1 − y) × log(1 − p)]. The mean divides "
        "the sum by the number of orders. PyTorch combines sigmoid and cross-entropy in a stable logits "
        "calculation. Passing a probability would cause it to be interpreted as a logit.", "",
        "### Numerical loss checks", "",
        "A zero logit corresponds to probability 0.5, giving an unweighted loss of ln(2). The "
        "comparisons use independent formulas and the measured float32 weight. Relative and absolute "
        "tolerances of 1e-6 accommodate float32 rounding.", "",
        loss_checks.to_markdown(index=False, floatfmt=".12g"), "",
        "Individual losses at large logits include confident correct and incorrect predictions.", "",
        extremes.to_markdown(index=False, floatfmt=".12g"), "",
        "### Synthetic logit gradients", "",
        "For two zero logits, the mean-loss derivatives are +0.5 / 2 for target 0 and −w × 0.5 / 2 "
        "for target 1. Gradient descent would lower the first logit and raise the second. Autograd "
        "differentiated only those two synthetic inputs. Both gradients were finite and their "
        "absolute-magnitude ratio matched the positive weight.", "",
        gradients.to_markdown(index=False, floatfmt=".12g"), "",
        "### Adam configuration and initialized state", "",
        adam_settings.to_markdown(index=False, disable_numparse=True), "",
        "The initial learning rate sets the step scale and was chosen before training. Beta 1 controls "
        "the running average of gradients (direction). Beta 2 controls the running average of squared "
        "gradients (scale). Epsilon stabilizes division when that scale is very small.", "",
        "Adam registered every trainable tensor exactly once. All model parameters, BatchNorm running "
        "statistics and batch counters compared equal to their pre-diagnostic snapshots. Model gradients "
        "remained `None` and Adam's per-parameter state remained empty. The network is still untrained. "
        "The synthetic checks establish loss behavior only. Predictive performance remains unmeasured.", "",
        "Task 18 checks passed. Tasks 19–21 remain pending.", "",
    ])


def main() -> None:
    """Verify the architecture, loss and optimizer before publishing both report sections."""
    pipeline, names, model_digest = load_stage2_pipeline()
    data = prepare_training_inputs(pipeline, names)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    input_dim = data.features.shape[1]
    model = CancellationMLP(input_dim).to(device="cpu", dtype=torch.float32)
    counts, manual_total, torch_total = verify_architecture(model, input_dim)
    sample = data.features[:5]
    logits = verify_forward(model, sample)
    report = render_report(data, pipeline, model_digest, counts, manual_total, torch_total, sample, logits)
    report += "\n" + verify_loss_and_optimizer(model, data.targets, torch_total)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
