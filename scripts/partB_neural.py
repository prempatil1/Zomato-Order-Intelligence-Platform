"""Train the neural challenger or compare the frozen models with --compare-only."""

import argparse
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

from scripts.partB_cancel import (
    DEFAULT_LR, MODEL_PATH, TEST_PATH, TRAIN_PATH, TRAIN_SHA256, read_labels, verify_final_pipeline,
)
from src import neural_evaluation as comparison
from src.features import CATEGORICAL, INPUTS, NUMERIC
from src.neural import (
    CancellationMLP, TrainingEpoch, ValidationEpoch, evaluate_validation, make_adam,
    make_cancellation_loss, train_one_epoch,
)
from src.neural_checkpoint import CHECKPOINT_PATH, BestEpoch, CheckpointEvidence, capture_best, publish_best, verify_state


REPORT_PATH = Path("reports/partB_neural_challenger.md")
MODEL_SHA256 = "0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0"
SEED = 42
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8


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
        "Task 18 checks passed.", "",
    ])


@dataclass(frozen=True)
class InternalOrders:
    """One internal partition, with IDs in the same row order as both tensors."""

    features: torch.Tensor
    targets: torch.Tensor
    order_ids: pd.Index
    negatives: int
    positives: int


def split_training_orders(data: TrainingInputs) -> tuple[InternalOrders, InternalOrders]:
    """Split original training positions once and check the selected tensors against their IDs."""
    positions = np.arange(len(data.order_ids))
    assert len(positions) == 9568 and data.order_ids.is_unique
    fit_positions, val_positions = train_test_split(
        positions, test_size=0.2, random_state=SEED, stratify=data.targets[:, 0].numpy(),
    )
    assert not np.intersect1d(fit_positions, val_positions).size, "Internal positions overlap."
    np.testing.assert_array_equal(np.sort(np.concatenate([fit_positions, val_positions])), positions)

    partitions = []
    for selected, expected in [(fit_positions, (7654, 7153, 501)), (val_positions, (1914, 1789, 125))]:
        indices = torch.from_numpy(selected).long()
        features = data.features.index_select(0, indices)
        targets = data.targets.index_select(0, indices)
        ids = data.order_ids.take(selected)
        assert ids.is_unique and not ids.hasnans
        # Recover the original positions by ID and verify the feature and target rows together.
        recovered = data.order_ids.get_indexer(ids)
        np.testing.assert_array_equal(recovered, selected)
        assert torch.equal(features, data.features[recovered]) and torch.equal(targets, data.targets[recovered])
        assert features.shape == (len(ids), 30) and targets.shape == (len(ids), 1)
        for tensor in (features, targets):
            assert tensor.dtype == torch.float32 and tensor.device.type == "cpu" and torch.isfinite(tensor).all()
        negatives = (targets == 0).sum().item()
        positives = (targets == 1).sum().item()
        assert (len(ids), negatives, positives) == expected, "Internal stratification checkpoint differs."
        partitions.append(InternalOrders(features, targets, ids, negatives, positives))
    fitting, validation = partitions
    assert fitting.order_ids.intersection(validation.order_ids).empty, "An order ID appears in both subsets."
    return fitting, validation


def make_loaders(fitting: InternalOrders, validation: InternalOrders) -> tuple[DataLoader, DataLoader]:
    """Create paired datasets once, giving the fitting sampler its own advancing CPU generator."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    fit_loader = DataLoader(
        TensorDataset(fitting.features, fitting.targets), batch_size=256, shuffle=True,
        drop_last=False, num_workers=0, generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(validation.features, validation.targets), batch_size=256, shuffle=False,
        drop_last=False, num_workers=0,
    )
    sampler = fit_loader.sampler
    assert isinstance(sampler, RandomSampler) and not sampler.replacement
    assert sampler.generator is generator and sampler.num_samples == len(fitting.order_ids)
    assert isinstance(val_loader.sampler, SequentialSampler)
    return fit_loader, val_loader


def adam_step_counts(optimizer: torch.optim.Adam) -> dict[int, float]:
    """Read the step counter for each initialized parameter, keyed by tensor identity."""
    return {id(parameter): state["step"].item() for parameter, state in optimizer.state.items()}


def verify_updates(model: CancellationMLP, optimizer: torch.optim.Adam, before: dict[str, torch.Tensor],
                   epoch: TrainingEpoch, expected_parameters: int, previous_steps: int) -> pd.DataFrame:
    """Check one epoch's changes and the cumulative Adam and BatchNorm counters."""
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    scalar_count = sum(p.numel() for p in parameters.values())
    assert scalar_count == expected_parameters
    deltas = []
    for name, parameter in parameters.items():
        current = parameter.detach()
        assert torch.isfinite(current).all().item(), f"Non-finite parameter after training: {name}."
        deltas.append((current - before[name]).abs().max().item())
    changed = sum(delta > 0 for delta in deltas)
    if previous_steps == 0:
        assert changed > 0, "Adam did not change any trainable model tensor during the first epoch."
    counters = adam_step_counts(optimizer)
    assert counters.keys() == {id(p) for p in parameters.values()}, "Adam state membership differs."
    cumulative = previous_steps + epoch.optimizer_steps
    assert set(counters.values()) == {cumulative}, "Adam step counters disagree with cumulative updates."
    rows = [
        ("Trainable scalar parameters", str(scalar_count)),
        ("Trainable tensors changed", f"{changed} of {len(parameters)}"),
        ("Maximum absolute parameter change", f"{max(deltas):.10g}"),
        ("Adam parameters with state", str(len(counters))),
        ("Adam steps per parameter", str(int(min(counters.values())))),
    ]
    for name, layer in model.named_modules():
        if isinstance(layer, nn.BatchNorm1d):
            initial = before[f"{name}.num_batches_tracked"].item()
            current = layer.num_batches_tracked.item()
            assert current - initial == len(epoch.batch_sizes), f"Unexpected BatchNorm batch count for {name}."
            assert current == cumulative, f"Unexpected cumulative BatchNorm count for {name}."
            assert torch.isfinite(layer.running_mean).all() and torch.isfinite(layer.running_var).all()
            assert (layer.running_var >= 0).all(), f"Invalid BatchNorm running variance for {name}."
            rows.append((f"BatchNorm {name} batch counter", f"{initial} → {current}"))
    return pd.DataFrame(rows, columns=["Update check", "Observed"])


def verify_validation(model: CancellationMLP, loader: DataLoader, criterion: nn.BCEWithLogitsLoss,
                      optimizer: torch.optim.Adam) -> ValidationEpoch:
    """Evaluate once and verify that the trained state, accumulated gradients and Adam counters stay fixed."""
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    gradients = {name: None if p.grad is None else p.grad.detach().clone() for name, p in model.named_parameters()}
    steps = adam_step_counts(optimizer)
    result = evaluate_validation(model, loader, criterion)
    after = model.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in after.items():
        assert torch.equal(tensor, before[name]), f"Validation changed model state: {name}."
    for name, p in model.named_parameters():
        previous = gradients[name]
        if previous is None:
            assert p.grad is None, f"Validation created a gradient for {name}."
        else:
            assert p.grad is not None and torch.equal(p.grad, previous), f"Validation changed a gradient for {name}."
    assert adam_step_counts(optimizer) == steps, "Adam advanced during validation."
    return result


def render_first_epoch(data: TrainingInputs, fitting: InternalOrders, validation: InternalOrders,
                       fit_loader: DataLoader, val_loader: DataLoader, training: TrainingEpoch,
                       evaluated: ValidationEpoch, updates: pd.DataFrame, weight: torch.Tensor, lr: float) -> str:
    """Regenerate Task 19 evidence from epoch one of the fresh training run."""
    fit_ratio = fitting.negatives / fitting.positives
    split_rows = []
    loader_rows = []
    for name, subset, loader, result in [
        ("Fitting", fitting, fit_loader, training),
        ("Validation", validation, val_loader, evaluated),
    ]:
        n = len(subset.order_ids)
        split_rows.append((name, n, subset.negatives, f"{subset.negatives / n:.6%}", subset.positives,
                           f"{subset.positives / n:.6%}", str(tuple(subset.features.shape)),
                           str(tuple(subset.targets.shape))))
        loader_rows.append((name, type(loader.sampler).__name__, isinstance(loader.sampler, RandomSampler),
                            loader.batch_size, loader.drop_last, loader.num_workers, len(result.batch_sizes),
                            result.batch_sizes.count(loader.batch_size), result.batch_sizes[-1], result.rows))
    split_table = pd.DataFrame(split_rows, columns=[
        "Partition", "Orders", "Negatives", "Negative share", "Positives", "Positive share", "Features", "Targets",
    ])
    loader_table = pd.DataFrame(loader_rows, columns=[
        "Partition", "Sampler", "Shuffle", "Batch size", "Drop last", "Workers", "Batches", "Full batches",
        "Last batch", "Orders processed",
    ])
    metrics = pd.DataFrame([(1, training.loss, evaluated.loss, evaluated.average_precision, lr, training.optimizer_steps)],
                          columns=["Epoch", "Training weighted BCE", "Validation weighted BCE", "Validation AP",
                                   "Learning rate", "Optimizer steps"])
    full_ratio = (data.targets == 0).sum().item() / (data.targets == 1).sum().item()
    return "\n".join([
        "## Task 19 — Mini-batch training and validation", "",
        "### Internal split and data integrity", "",
        f"The prepared tensors came from the original {len(data.order_ids):,} training orders in "
        f"`{TRAIN_PATH.as_posix()}` (SHA-256 `{data.training_digest}`). The runner split row positions "
        f"once with scikit-learn's `train_test_split`, stratifying on `cancelled` with seed {SEED} "
        "and reserving 20% for validation. The positions covered every original row exactly once. "
        "The subsets had unique, disjoint order IDs. Looking up their IDs reproduced their features "
        "and targets in order. Both tensors retained finite CPU float32 values.", "",
        split_table.to_markdown(index=False), "",
        "The assignment requires the fitted Stage 2 preprocessing. Its unsupervised statistics include "
        "all original training orders, including the internal validation rows. The original Part A "
        "test partition remains reserved for final evaluation.", "",
        "### Fitting-only class weighting", "",
        f"The fitting negative-to-positive ratio was {fitting.negatives:,} / {fitting.positives:,} = "
        f"{fit_ratio:.15f}. The configured float32 weight was {weight.item():.15f}. The Task 18 reference "
        f"of {full_ratio:.15f} used the full training class counts. Stratification preserves class shares "
        "approximately, so the fitting subset has a slightly different ratio. The fitting and validation "
        "losses used the same criterion constructed exclusively from the fitting labels.", "",
        "### DataLoader configuration", "",
        loader_table.to_markdown(index=False), "",
        "Each dataset pairs a feature row with its target. Mini-batches let Adam update after a group of "
        "orders. The fitting sampler shuffles without replacement to vary batch composition. Its CPU generator "
        f"is seeded once with {SEED}. Sequential validation preserves the stored order IDs. Both loaders "
        "include their final partial batch.", "",
        "### Five-step training loop", "",
        "Training mode enables BatchNorm to update its running statistics. Each batch followed these steps.", "",
        "1. Clear gradients left by the preceding batch.",
        "2. Pass features through the network to produce one raw logit per order.",
        "3. Compute mean fitting-weighted binary cross-entropy against the batch targets.",
        "4. Backpropagate the loss to calculate a gradient for each trainable tensor.",
        "5. Apply one Adam update using those gradients.", "",
        f"Epoch 1 completed {training.optimizer_steps} updates. The runner multiplied each mean batch "
        "loss by its batch size, summed these contributions and divided by the processed row count. "
        "The training loss summarizes predictions from successive model states during the epoch.", "",
        "### Parameter updates", "",
        updates.to_markdown(index=False, disable_numparse=True), "",
        "Every trainable tensor received finite gradients in every batch and remained finite after fitting. "
        "Adam's per-parameter counters matched the completed updates. Both BatchNorm layers retained finite "
        "running means and nonnegative finite running variances.", "",
        "### Validation evaluation", "",
        f"Evaluation used the fixed post-epoch weights and sample-weighted loss over {evaluated.rows:,} orders "
        f"in {len(evaluated.batch_sizes)} batches. The runner computed class-1 average precision once over "
        "the complete set of sigmoid probabilities. The no-skill AP reference was the observed positive "
        f"prevalence, {evaluated.no_skill_ap:.8f}. All logits, probabilities and losses were finite. "
        f"Probabilities ranged from {evaluated.probabilities.min().item():.8f} to "
        f"{evaluated.probabilities.max().item():.8f}. Collected targets matched the stored validation order.", "",
        "Evaluation mode fixed BatchNorm statistics and inference mode disabled gradient tracking for all "
        "forward passes. Model parameters, BatchNorm buffers, existing gradients and Adam step counters "
        "matched the snapshots taken immediately before validation.", "",
        "### One-epoch training-loop verification", "",
        metrics.to_markdown(index=False, floatfmt=(".0f", ".8f", ".8f", ".8f", ".6f", ".0f")), "",
        "### Limitations and next steps", "",
        "This first epoch verifies the training and evaluation machinery and counts toward the fresh "
        "Task 20 run's 60-epoch budget.", "",
        "Task 19 checks passed.", "",
    ])


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    validation_loss: float
    ap: float
    lr_used: float
    lr_next: float
    reduced: bool
    new_best: bool
    best_ap: float
    wait: int
    updates: int
    cumulative_updates: int


def verify_history(history: list[EpochRecord], best: BestEpoch, stop_reason: str) -> None:
    """Replay selection, plateau timing and update counts from the unrounded records without training."""
    assert 1 <= len(history) <= MAX_EPOCHS
    scores = [row.ap for row in history]
    assert best.ap == max(scores) and best.epoch == scores.index(max(scores)) + 1
    expected_lr = 0.001
    scheduler_wait = 0
    total_updates = 0
    for epoch, row in enumerate(history, start=1):
        prefix = scores[:epoch]
        peak = max(prefix)
        first_peak_epoch = prefix.index(peak) + 1
        assert row.epoch == epoch and row.best_ap == peak and row.new_best == (epoch == first_peak_epoch)
        assert row.wait == epoch - first_peak_epoch
        if epoch < len(history):
            assert row.wait < EARLY_STOPPING_PATIENCE, "Training continued past the stopping condition."
        total_updates += row.updates
        assert row.updates == 30 and row.cumulative_updates == total_updates == 30 * epoch
        assert row.lr_used == expected_lr and math.isfinite(row.lr_used) and row.lr_used > 0
        scheduler_wait = 0 if row.new_best else scheduler_wait + 1
        if scheduler_wait > 3:
            candidate = max(expected_lr * 0.5, 1e-6)
            if expected_lr - candidate > 1e-8:
                expected_lr = candidate
            scheduler_wait = 0
        assert row.lr_next == expected_lr and 0 < row.lr_next <= row.lr_used
        assert row.reduced == (row.lr_next < row.lr_used)
    patience_reached = history[-1].wait == EARLY_STOPPING_PATIENCE
    assert patience_reached or len(history) == MAX_EPOCHS, "Training ended before either stopping condition."
    assert stop_reason == ("validation AP patience reached" if patience_reached else "epoch cap reached")


def train_and_publish(model: CancellationMLP, data: TrainingInputs, model_digest: str,
                      manual_total: int, parameter_count: int) -> str:
    """Run a single fresh fit, select by full-validation AP, then verify and publish its best state."""
    fitting, validation = split_training_orders(data)
    fit_loader, val_loader = make_loaders(fitting, validation)
    criterion = make_cancellation_loss(fitting.targets)
    expected_weight = fitting.targets.new_tensor([fitting.negatives / fitting.positives])
    weight = criterion.pos_weight
    assert weight.shape == (1,) and weight.dtype == torch.float32 and weight.device.type == "cpu"
    assert torch.equal(weight, expected_weight), "Incorrect fitting-only loss weight."
    optimizer = make_adam(model)
    assert not optimizer.state and all(p.grad is None for p in model.parameters())
    assert optimizer.param_groups[0]["lr"] == 0.001
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, threshold=0.0, threshold_mode="abs",
        cooldown=0, min_lr=1e-6, eps=1e-8,
    )
    history: list[EpochRecord] = []
    best: BestEpoch | None = None
    wait = 0
    cumulative_updates = 0
    stop_reason = "epoch cap reached"
    for epoch in range(1, MAX_EPOCHS + 1):
        lr_used = optimizer.param_groups[0]["lr"]
        before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        training = train_one_epoch(model, fit_loader, criterion, optimizer)
        assert training.rows == len(fitting.order_ids) and training.batch_sizes == (256,) * 29 + (230,)
        assert training.optimizer_steps == len(training.batch_sizes)
        updates = verify_updates(model, optimizer, before, training, parameter_count, cumulative_updates)
        cumulative_updates += training.optimizer_steps
        assert cumulative_updates == epoch * len(fit_loader)
        evaluated = verify_validation(model, val_loader, criterion, optimizer)
        assert evaluated.rows == len(validation.order_ids) and evaluated.batch_sizes == (256,) * 7 + (122,)
        assert torch.equal(evaluated.targets, validation.targets) and torch.equal(criterion.pos_weight, expected_weight)
        assert all(math.isfinite(value) and value >= 0 for value in (training.loss, evaluated.loss))
        validation_ap = evaluated.average_precision
        assert 0 <= validation_ap <= 1, "Invalid full-validation AP."
        if epoch == 1:
            first_section = render_first_epoch(data, fitting, validation, fit_loader, val_loader, training,
                                              evaluated, updates, weight, lr_used)

        new_best = best is None or validation_ap > best.ap
        if new_best:
            best = capture_best(epoch, model, evaluated)
            wait = 0
        else:
            wait += 1
        assert best is not None
        adam_before_scheduler = adam_step_counts(optimizer)
        scheduler.step(validation_ap)
        lr_next = optimizer.param_groups[0]["lr"]
        assert adam_step_counts(optimizer) == adam_before_scheduler, "Scheduler changed Adam step counters."
        reduced = lr_next < lr_used
        history.append(EpochRecord(epoch, training.loss, evaluated.loss, validation_ap, lr_used, lr_next,
                                   reduced, new_best, best.ap, wait, training.optimizer_steps, cumulative_updates))
        next_rate = f" -> {lr_next:g}" if reduced else ""
        print(f"Epoch {epoch:02d}  train BCE {training.loss:.8f}  val BCE {evaluated.loss:.8f}  "
              f"val AP {validation_ap:.10f}  lr {lr_used:g}{next_rate}  wait {wait}/{EARLY_STOPPING_PATIENCE}",
              flush=True)
        # Patience takes precedence if its eighth miss falls on epoch 60.
        if wait == EARLY_STOPPING_PATIENCE:
            stop_reason = "validation AP patience reached"
            break

    assert best is not None and len(history) == epoch
    verify_history(history, best, stop_reason)
    print(f"Stopped at epoch {epoch} ({stop_reason}). Best epoch {best.epoch}, validation AP {best.ap:.10f}.")
    checkpoint = publish_best(model, best, val_loader, criterion)
    print(f"Verified {CHECKPOINT_PATH.as_posix()} ({checkpoint.size:,} bytes, SHA-256 {checkpoint.sha256}). "
          f"Max reload logit difference {checkpoint.reload_errors.max().item():.9g}.")
    section = render_training_report(history, best, stop_reason, data, model_digest, manual_total, fitting,
                                     validation, weight, optimizer, checkpoint)
    return first_section + "\n" + section


def render_training_report(history: list[EpochRecord], best: BestEpoch, stop_reason: str, data: TrainingInputs,
                           model_digest: str, manual_total: int, fitting: InternalOrders, validation: InternalOrders,
                           weight: torch.Tensor, optimizer: torch.optim.Adam, checkpoint: CheckpointEvidence) -> str:
    """Format measured epoch history, selection, restoration and file integrity evidence."""
    first, last = history[0], history[-1]
    winner = history[best.epoch - 1]
    group = optimizer.param_groups[0]
    reductions = [row for row in history if row.reduced]
    changes = ", ".join(f"epoch {r.epoch} ({r.lr_used:g} → {r.lr_next:g})" for r in reductions)
    records = pd.DataFrame([vars(row) for row in history])
    records.columns = ["Epoch", "Training BCE", "Validation BCE", "Validation AP", "LR used", "LR next",
                       "LR reduced", "New best", "Best AP so far", "Epochs without improvement",
                       "Optimizer updates", "Cumulative updates"]
    records["Stopping event"] = [""] * (len(history) - 1) + [stop_reason]
    comparisons = []
    for name, errors in [("Restored vs best epoch", checkpoint.restoration_errors),
                         ("Fresh reload vs best epoch", checkpoint.reload_errors),
                         ("Fresh reload vs restored", checkpoint.restored_reload_errors)]:
        comparisons.append((name, errors.numel(), errors.max().item(), errors.double().mean().item()))
    differences = pd.DataFrame(comparisons, columns=["Raw logits compared", "Orders", "Max abs. error", "Mean abs. error"])
    samples = pd.DataFrame({
        "Validation order ID": validation.order_ids[:5],
        "Best-epoch logit": best.logits[:5, 0].tolist(),
        "Reloaded logit": checkpoint.reloaded.logits[:5, 0].tolist(),
        "Absolute difference": checkpoint.reload_errors[:5, 0].tolist(),
    })
    early_stop = last.wait == EARLY_STOPPING_PATIENCE
    return "\n".join([
        "## Task 20 — Learning-rate scheduling, early stopping and model checkpoint", "",
        "### Training configuration and reproducibility", "",
        f"The run used `{TRAIN_PATH.as_posix()}` (SHA-256 `{data.training_digest}`) and the fitted "
        f"Stage 2 preprocessing from `{MODEL_PATH.as_posix()}` (SHA-256 `{model_digest}`). "
        f"Python {platform.python_version()} and PyTorch {torch.__version__} ran on {data.features.device}. "
        f"Python, NumPy and PyTorch used seed {SEED}. A fresh He-initialized "
        f"{data.features.shape[1]} → 64 → 32 → 1 network had {manual_total:,} trainable scalars by formula "
        f"and {checkpoint.parameter_count:,} by PyTorch. Task 19's five-step loop supplied epoch 1 of this run.", "",
        f"The fixed stratified split supplied {len(fitting.order_ids):,} fitting and {len(validation.order_ids):,} "
        f"validation orders. Both losses used the fitting-only float32 positive weight {weight.item():.15f}. "
        "Both loaders used batches of 256, retained the partial batch and used zero workers. The fitting "
        "generator was seeded once and advanced between epochs. Validation order stayed fixed. "
        f"Adam started at LR {first.lr_used:g}, with betas {group['betas']}, epsilon {group['eps']:g}, "
        f"weight decay {group['weight_decay']:g} and AMSGrad {group['amsgrad']}.", "",
        "### Learning-rate scheduler", "",
        "ReduceLROnPlateau monitored unrounded full-validation average precision in max mode. A higher "
        "AP is better. Settings were factor 0.5, patience 3, absolute improvement threshold 0, cooldown 0, "
        "minimum LR 1e-6 and epsilon 1e-8. On the fourth consecutive miss, the scheduler can halve the rate "
        "for the next epoch, subject to the floor and epsilon. LR used and LR next were read directly from "
        "Adam before fitting and after the scheduler step.", "",
        (f"Observed {len(reductions)} reductions at {changes}." if reductions else
         "Observed zero reductions during the completed epochs."), "",
        "### Early stopping and checkpoint selection", "",
        f"Each strictly higher AP replaced the best snapshot and reset the stopping counter. Equal scores "
        f"retained the earlier epoch. Each snapshot included independent CPU copies of all weights, "
        f"BatchNorm buffers and aligned raw validation logits. Eight consecutive misses stop training. "
        f"A rate reduction leaves this counter running. The cap is {MAX_EPOCHS} epochs. If both limits "
        "coincide, the recorded reason is validation AP patience.", "",
        "### Complete epoch history", "",
        "Losses are sample-count-weighted mean BCE. AP uses all validation probabilities in a single ranking.", "",
        records.to_markdown(index=False, floatfmt=".16g"), "",
        "### Training summary", "",
        f"Completed **{len(history)} epochs** and **{last.cumulative_updates:,} Adam updates**. "
        f"Best epoch **{best.epoch}** had validation AP **{best.ap:.16g}**, training BCE {winner.train_loss:.10f} "
        f"and validation BCE {winner.validation_loss:.10f}. Maximum validation AP selected the checkpoint. "
        f"The final attempted epoch was {last.epoch}, with validation AP {last.ap:.16g}, validation BCE "
        f"{last.validation_loss:.10f} and {last.wait} consecutive misses. Stopping reason: {stop_reason}. "
        f"Early stopping triggered: {'yes' if early_stop else 'no'}. Initial LR was {first.lr_used:g} "
        f"and final post-scheduler LR was {last.lr_next:g}. Validation no-skill AP was "
        f"{checkpoint.restored.no_skill_ap:.10f}.", "",
        "### Best-state restoration", "",
        f"Strict restoration matched every captured parameter and buffer exactly. Restored validation BCE "
        f"was {checkpoint.restored.loss:.10f} and AP was {checkpoint.restored.average_precision:.16g}. "
        "Evaluation used the original sequential validation loader with gradients disabled. Restored AP "
        "matched the selected epoch and reloaded AP matched restored AP with absolute tolerance 1e-12.", "",
        "### Model artefact and reload verification", "",
        f"`{CHECKPOINT_PATH.as_posix()}` contains only the restored network's state dictionary. "
        f"Published size: **{checkpoint.size:,} bytes** ({checkpoint.size / 1_000_000:.6f} decimal MB). "
        f"The strict 25,000,000-byte limit passed. SHA-256 of the published bytes: `{checkpoint.sha256}`.", "",
        f"A fresh CPU CancellationMLP of the same architecture loaded the staged state with "
        f"`map_location=\"cpu\", weights_only=True` and `strict=True`. Its {checkpoint.parameter_count:,} "
        "trainable scalars and all persistent buffers matched the restored state exactly. Full-validation "
        f"reload AP was {checkpoint.reloaded.average_precision:.16g}.", "",
        differences.to_markdown(index=False, floatfmt=".12g"), "",
        "First five orders in validation order", "", samples.to_markdown(index=False, floatfmt=".12g"), "",
        "**PASS.** All raw logit comparisons used zero relative tolerance and absolute tolerance 1e-6. "
        "The checked file was published after verification. Its SHA-256 identifies these serialized bytes.", "",
        "**Load model files only from trusted sources.** Weights-only loading reduces deserialization risk. "
        "Inference also requires the fitted Stage 2 preprocessing prefix and its restaurant lookup.", "",
        "### Limitations and next steps", "",
        f"The network was fitted on {len(fitting.order_ids):,} orders. Assignment-mandated Stage 2 "
        f"preprocessing used all {len(data.order_ids):,} original training orders, including those later "
        "reserved for internal validation. Using the same validation partition for scheduling and selection "
        "can make the best observed AP optimistic. Data are synthetic and weighted BCE probabilities may "
        "need calibration for live orders. Held-out performance remains unmeasured for the challenger. "
        "Task 21 will compare the frozen neural checkpoint and Stage 2 classifier on the same original "
        "held-out orders, using thresholds selected independently of those orders.", "",
        "Task 20 checks passed. Task 21 remains pending.", "",
    ])


def compare_only() -> None:
    """Freeze the validation-selected cutoff before opening the held-out split, then publish numerical evidence."""
    previous = REPORT_PATH.read_text(encoding="utf-8")
    hashes = comparison.artifact_hashes()
    pipeline, names, model_digest = load_stage2_pipeline()
    assert model_digest == hashes[MODEL_PATH] and MODEL_PATH.stat().st_size == 3489
    data = prepare_training_inputs(pipeline, names)
    logistic_cutoff = comparison.classical_threshold(data.training_digest, len(data.order_ids))
    record = comparison.recorded_checkpoint(previous, hashes, data.training_digest)
    torch.manual_seed(SEED)
    model, frozen_state = comparison.load_frozen_network(len(names), hashes[CHECKPOINT_PATH])

    fitting, validation = split_training_orders(data)
    _, val_loader = make_loaders(fitting, validation)
    criterion = make_cancellation_loss(fitting.targets)
    validated = evaluate_validation(model, val_loader, criterion)
    verify_state(model.state_dict(), frozen_state)
    assert torch.equal(validated.targets, validation.targets)
    val_scores = comparison.validation_scores(validated, validation.order_ids, record)
    val_labels = pd.Series(validation.targets[:, 0].numpy().astype(int), index=validation.order_ids)
    selection = comparison.select_validation_threshold(val_labels, val_scores)
    neural_cutoff = selection.threshold
    print(f"Frozen neural validation threshold {neural_cutoff:.2f}. Scoring both models on the original test split.")

    test_digest = comparison.fingerprint(TEST_PATH)
    labels = read_labels(TEST_PATH)
    assert labels.value_counts().to_dict() == {0: 2235, 1: 157} and len(labels) == 2392
    assert data.order_ids.intersection(labels.index).empty, "Training and test order IDs overlap."
    checkout = pd.read_csv(TEST_PATH, usecols=["order_id", *INPUTS], index_col="order_id",
                           skip_blank_lines=False).loc[:, INPUTS]
    pd.testing.assert_index_equal(checkout.index, labels.index, exact=True)
    classes = pipeline.named_steps["model"].classes_
    probabilities = pipeline.predict_proba(checkout)
    assert probabilities.shape == (len(checkout), 2) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
    logistic_scores = pd.DataFrame(probabilities, index=checkout.index, columns=classes)[1]
    matrix = dense_float32(pipeline[:-1].transform(checkout))
    assert matrix.shape == (len(labels), len(names))
    neural_scores = comparison.heldout_neural_scores(model, torch.from_numpy(matrix), checkout.index)
    verify_state(model.state_dict(), frozen_state)

    classical, logistic_checks = comparison.heldout_metrics(labels, logistic_scores, logistic_cutoff)
    neural, neural_checks = comparison.heldout_metrics(labels, neural_scores, neural_cutoff)
    # Historical checks are references only. Every report cell comes from the current score vectors.
    assert [classical[k] for k in ("TN", "FP", "FN", "TP", "Flagged", "Total cost INR")] == [
        2003, 232, 76, 81, 313, 12600,
    ], "Frozen logistic operating point differs from Tasks 14 and 16."
    np.testing.assert_allclose(classical["Test AP"], 0.33446011, rtol=0, atol=0.5e-8)
    classical.update({"Model": "Default Logistic Regression", "Fitting orders": len(data.order_ids),
                      "Selection source": "Five-fold training OOF"})
    neural.update({"Model": "Neural challenger", "Fitting orders": len(fitting.order_ids),
                   "Selection source": "Internal neural validation"})
    checks = pd.concat([logistic_checks.assign(Model=classical["Model"]), neural_checks.assign(Model=neural["Model"])])
    assert comparison.artifact_hashes() == hashes, "Comparison changed a frozen artefact."
    report = comparison.render_comparison(previous, hashes, data.training_digest, test_digest, record,
                                          validated, selection, labels, classical, neural, checks)
    comparison.write_report(REPORT_PATH, previous, report)
    for row in (classical, neural):
        print(f"{row['Model']}: AP {row['Test AP']:.8f}, recall {row['Recall']:.6f}, "
              f"precision {row['Precision']:.6f}, INR {row['INR per 1,000']:,.2f} per 1,000.")
    print(report.rstrip().splitlines()[-1])


def main() -> None:
    """Dispatch comparison before entering any initialization diagnostics or training routines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-only", action="store_true", help="Score the verified saved models without training.")
    if parser.parse_args().compare_only:
        compare_only()
        return
    previous = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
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
    print(f"Tasks 17 and 18 passed. Parameter counts agree: manual {manual_total:,}, PyTorch {torch_total:,}.")
    report += "\n" + train_and_publish(model, data, model_digest, manual_total, torch_total)
    comparison.write_report(REPORT_PATH, previous, comparison.pending_after_training(report, previous))
    print(f"Task 20 checks passed. Wrote {REPORT_PATH.as_posix()}.")


if __name__ == "__main__":
    main()
