"""PyTorch model, fitting and validation for the checkout-time cancellation challenger."""

from dataclasses import dataclass

import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler, TensorDataset


class CancellationMLP(nn.Module):
    """Map each preprocessed checkout row to one raw cancellation logit."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError("input_dim must be a positive integer.")

        self.input_dim = input_dim
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # BatchNorm1d already initializes its scales to one and its shifts to zero.
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                # Scale the initial weights by the number of inputs to this layer.
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return a (batch_size, 1) logit tensor in the input row order."""
        if not isinstance(features, torch.Tensor) or not features.is_floating_point():
            raise TypeError("Expected a floating-point tensor of checkout features.")
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected a two-dimensional tensor with {self.input_dim} features.")
        return self.layers(features)


def positive_class_weight(fitting_targets: torch.Tensor) -> torch.Tensor:
    """Return one float32 positive-class weight from the labels supplied for this fit."""
    if not isinstance(fitting_targets, torch.Tensor):
        raise TypeError("Fitting targets must be a torch.Tensor.")
    if fitting_targets.ndim != 2 or fitting_targets.shape[1] != 1 or fitting_targets.numel() == 0:
        raise ValueError("Expected a nonempty fitting-target tensor of shape (N, 1).")
    if fitting_targets.dtype != torch.float32:
        raise TypeError("Fitting targets must have dtype torch.float32.")
    if fitting_targets.device.type != "cpu":
        raise ValueError("Fitting targets must be on the CPU.")
    if not torch.isfinite(fitting_targets).all().item():
        raise ValueError("Fitting targets must be finite.")

    negative = (fitting_targets == 0).sum().item()
    positive = (fitting_targets == 1).sum().item()
    if negative + positive != fitting_targets.numel():
        raise ValueError("Fitting targets must contain only binary values 0 and 1.")
    if positive == 0:
        raise ValueError("Cannot calculate pos_weight without positive fitting targets.")
    if negative == 0:
        raise ValueError("Cannot calculate pos_weight without negative fitting targets.")
    weight = fitting_targets.new_tensor([negative / positive])
    if not torch.isfinite(weight).item() or weight.item() <= 0:
        raise ValueError("The calculated pos_weight must be finite and strictly positive.")
    return weight


def make_cancellation_loss(fitting_targets: torch.Tensor) -> nn.BCEWithLogitsLoss:
    """Build a mean weighted binary loss that accepts the network's raw logits."""
    return nn.BCEWithLogitsLoss(pos_weight=positive_class_weight(fitting_targets), reduction="mean")


def make_adam(model: CancellationMLP) -> torch.optim.Adam:
    """Register the supplied model's trainable tensors with a fresh Adam optimizer."""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.Adam(
        parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False,
    )


@dataclass(frozen=True)
class TrainingEpoch:
    loss: float
    rows: int
    batch_sizes: tuple[int, ...]
    optimizer_steps: int


@dataclass(frozen=True)
class ValidationEpoch:
    loss: float
    average_precision: float
    no_skill_ap: float
    targets: torch.Tensor
    logits: torch.Tensor
    probabilities: torch.Tensor
    rows: int
    batch_sizes: tuple[int, ...]


def check_batch(model: CancellationMLP, features: torch.Tensor, targets: torch.Tensor) -> None:
    """Check the CPU checkout and binary target tensors before a forward pass."""
    assert targets.shape == (len(features), 1) and features.shape == (len(targets), model.input_dim)
    for values in (features, targets):
        assert values.device.type == "cpu" and values.dtype == torch.float32
        assert torch.isfinite(values).all().item(), "Non-finite batch input."
    assert ((targets == 0) | (targets == 1)).all().item(), "Expected binary targets."


def check_loss(logits: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor) -> None:
    """Check one raw logit per target and one finite, nonnegative batch loss."""
    assert logits.shape == targets.shape and torch.isfinite(logits).all().item()
    assert loss.ndim == 0 and torch.isfinite(loss).item() and loss.item() >= 0


def train_one_epoch(model: CancellationMLP, loader: DataLoader, criterion: nn.BCEWithLogitsLoss,
                    optimizer: torch.optim.Adam) -> TrainingEpoch:
    """Update the model once per fitting batch and average batch losses by order count."""
    model.train()
    assert all(module.training for module in model.modules()), "Every layer must be in training mode."
    assert criterion.reduction == "mean", "Epoch aggregation requires batch mean losses."
    parameters = [p for p in model.parameters() if p.requires_grad]
    sizes = []
    loss_sum = 0.0
    steps = 0
    for features, targets in loader:
        check_batch(model, features, targets)
        size = len(targets)
        assert size > 1, "Training BatchNorm requires more than one order per batch."
        optimizer.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in parameters), "Previous batch gradients were not cleared."
        logits = model(features)
        loss = criterion(logits, targets)
        check_loss(logits, targets, loss)
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all().item(), (
                    f"Missing or non-finite gradient for {name}."
                )
        optimizer.step()
        steps += 1
        sizes.append(size)
        loss_sum += loss.item() * size

    rows = sum(sizes)
    assert rows == len(loader.dataset) and rows > 0, "Fitting loader did not cover the dataset."
    assert steps == len(sizes) == len(loader), "Expected one update per fitting batch."
    return TrainingEpoch(loss_sum / rows, rows, tuple(sizes), steps)


@torch.inference_mode()
def evaluate_validation(model: CancellationMLP, loader: DataLoader, criterion: nn.BCEWithLogitsLoss) -> ValidationEpoch:
    """Collect predictions in validation order and calculate one AP across the complete partition."""
    model.eval()
    assert not torch.is_grad_enabled() and all(not module.training for module in model.modules())
    assert isinstance(loader.dataset, TensorDataset) and isinstance(loader.sampler, SequentialSampler)
    assert criterion.reduction == "mean", "Validation aggregation requires batch mean losses."
    batch_targets, batch_logits, batch_probabilities = [], [], []
    sizes = []
    loss_sum = 0.0
    for features, targets in loader:
        check_batch(model, features, targets)
        logits = model(features)
        assert not logits.requires_grad and logits.grad_fn is None
        loss = criterion(logits, targets)
        check_loss(logits, targets, loss)
        batch_targets.append(targets)
        batch_logits.append(logits)
        batch_probabilities.append(torch.sigmoid(logits))
        sizes.append(len(targets))
        loss_sum += loss.item() * len(targets)

    rows = sum(sizes)
    assert rows == len(loader.dataset) and rows > 0 and len(sizes) == len(loader)
    targets = torch.cat(batch_targets)
    logits = torch.cat(batch_logits)
    probabilities = torch.cat(batch_probabilities)
    assert targets.shape == logits.shape == probabilities.shape == (rows, 1)
    assert torch.equal(targets, loader.dataset.tensors[1]), "Validation target order changed."
    assert torch.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    ap = float(average_precision_score(targets[:, 0].numpy(), probabilities[:, 0].numpy(), pos_label=1))
    assert 0 <= ap <= 1, "Invalid validation average precision."
    prevalence = (targets == 1).sum().item() / rows
    return ValidationEpoch(loss_sum / rows, ap, prevalence, targets, logits, probabilities, rows, tuple(sizes))
