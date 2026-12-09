"""PyTorch architecture for the checkout-time cancellation challenger."""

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
