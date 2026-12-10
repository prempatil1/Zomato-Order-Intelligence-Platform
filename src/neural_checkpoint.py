"""Capture and publish the internally validated cancellation network."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.neural import CancellationMLP, ValidationEpoch, evaluate_validation


CHECKPOINT_PATH = Path("models/cancel_mlp.pt")
LOGIT_ATOL = 1e-6
AP_ATOL = 1e-12


@dataclass(frozen=True)
class BestEpoch:
    epoch: int
    ap: float
    state: dict[str, torch.Tensor]
    logits: torch.Tensor


@dataclass(frozen=True)
class CheckpointEvidence:
    restored: ValidationEpoch
    reloaded: ValidationEpoch
    restoration_errors: torch.Tensor
    reload_errors: torch.Tensor
    restored_reload_errors: torch.Tensor
    parameter_count: int
    size: int
    sha256: str


def verify_state(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    """Check exact CPU weights and persistent buffers, including BatchNorm statistics."""
    assert actual.keys() == expected.keys(), "Checkpoint keys differ from the model state."
    for name, reference in expected.items():
        value = actual[name]
        assert value.device.type == "cpu" and value.dtype == reference.dtype and value.shape == reference.shape
        if value.is_floating_point():
            assert torch.isfinite(value).all().item(), f"Non-finite checkpoint tensor: {name}."
        if name.endswith(".running_var"):
            assert (value >= 0).all().item(), f"Negative BatchNorm variance: {name}."
        assert torch.equal(value, reference), f"Checkpoint value differs: {name}."


def capture_best(epoch: int, model: CancellationMLP, validation: ValidationEpoch) -> BestEpoch:
    """Freeze this epoch's entire state and validation logits before Adam can update the model again."""
    live = model.state_dict()
    state = {name: tensor.detach().cpu().clone() for name, tensor in live.items()}
    verify_state(state, live)
    for name, snapshot in state.items():
        assert snapshot.untyped_storage().data_ptr() != live[name].untyped_storage().data_ptr()
    return BestEpoch(epoch, validation.average_precision, state, validation.logits.detach().cpu().clone())


def logit_errors(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Enforce the absolute tolerance on every raw validation logit and retain its error."""
    assert actual.shape == reference.shape == (1914, 1)
    for tensor in (actual, reference):
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=LOGIT_ATOL)
    return (actual - reference).abs()


def publish_best(model: CancellationMLP, best: BestEpoch, loader: DataLoader,
                 criterion: nn.BCEWithLogitsLoss) -> CheckpointEvidence:
    """Restore the winner, verify a staged state_dict on all validation rows, then replace the final file."""
    model.load_state_dict(best.state, strict=True)
    model.eval()
    verify_state(model.state_dict(), best.state)
    restored = evaluate_validation(model, loader, criterion)
    verify_state(model.state_dict(), best.state)
    restoration_errors = logit_errors(restored.logits, best.logits)
    assert math.isclose(restored.average_precision, best.ap, rel_tol=0, abs_tol=AP_ATOL), "Restored AP differs."

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CHECKPOINT_PATH.parent) as directory:
        staged = Path(directory) / CHECKPOINT_PATH.name
        torch.save(model.state_dict(), staged)
        staged_size = staged.stat().st_size
        assert 0 < staged_size < 25_000_000, f"Invalid checkpoint size: {staged_size:,} bytes."
        # Load only the local file written above. Keep any existing checkpoint until all checks pass.
        loaded = torch.load(staged, map_location="cpu", weights_only=True)
        verify_state(loaded, best.state)
        fresh = CancellationMLP(model.input_dim).to(device="cpu", dtype=torch.float32)
        assert fresh is not model
        fresh.load_state_dict(loaded, strict=True)
        fresh.eval()
        parameter_count = sum(p.numel() for p in fresh.parameters() if p.requires_grad)
        assert parameter_count == 4289
        verify_state(fresh.state_dict(), best.state)
        reloaded = evaluate_validation(fresh, loader, criterion)
        verify_state(fresh.state_dict(), best.state)
        assert torch.equal(reloaded.targets, restored.targets)
        reload_errors = logit_errors(reloaded.logits, best.logits)
        restored_reload_errors = logit_errors(reloaded.logits, restored.logits)
        assert math.isclose(reloaded.average_precision, restored.average_precision, rel_tol=0, abs_tol=AP_ATOL)
        staged_hash = hashlib.sha256(staged.read_bytes()).hexdigest()
        staged.replace(CHECKPOINT_PATH)

    size = CHECKPOINT_PATH.stat().st_size
    digest = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
    assert (size, digest) == (staged_size, staged_hash), "Published bytes differ from the verified file."
    return CheckpointEvidence(restored, reloaded, restoration_errors, reload_errors, restored_reload_errors,
                              parameter_count, size, digest)
