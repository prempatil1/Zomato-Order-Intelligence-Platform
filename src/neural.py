"""PyTorch architecture, fitting loss and optimizer for the checkout-time cancellation challenger."""

import torch
from torch import nn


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
