"""Quantum feature encodings, automatic qubit scaling, and re-uploading extractors.

Implements IEEE TQE 2026 automatic qubit scaling:
    n = ceil(log2(max(d_in, d_out)))
along with L2 normalization, zero padding, and compressed feature extraction
for interleaved quantum data re-uploading.
"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from typing import Tuple


def compute_qubit_count(
    d_in: int,
    d_out: int = 2,
    q_dim_cap: int = 64,
    max_qubits: int = 10,
) -> int:
    """Compute number of qubits n = ceil(log2(max(d_in, d_out))) subject to cap."""
    effective_dim = min(max(d_in, d_out), q_dim_cap)
    n = int(math.ceil(math.log2(effective_dim)))
    n = max(2, min(n, max_qubits))
    return n


def prepare_amplitude_features(
    x: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Prepare normalized 2^n amplitude statevector features from input tensor x.

    Args:
        x: Tensor of shape (..., d_in)
        n_qubits: Number of quantum wires, requires target dimension 2^n

    Returns:
        Tensor of shape (..., 2^n_qubits) normalized such that sum(|x_i|^2) = 1.
    """
    target_dim = 2 ** n_qubits
    curr_dim = x.shape[-1]

    if curr_dim < target_dim:
        pad_size = target_dim - curr_dim
        # Pad along the last dimension: (pad_left, pad_right)
        x_padded = F.pad(x, (0, pad_size), mode="constant", value=0.0)
    elif curr_dim > target_dim:
        # Sliced or pooled to target_dim
        x_padded = x[..., :target_dim]
    else:
        x_padded = x

    # Safe L2 Normalization: sum_j |x_j|^2 = 1
    norm = torch.norm(x_padded, p=2, dim=-1, keepdim=True)
    zero_state = torch.zeros_like(x_padded)
    zero_state[..., 0] = 1
    return torch.where(norm > 0, x_padded / torch.where(norm > 0, norm, 1), zero_state)


def extract_reuploading_features(
    x: torch.Tensor,
    n_qubits: int,
) -> torch.Tensor:
    """Extract an n-dimensional feature vector z in R^n for interleaved data re-uploading.

    Uses grouped average pooling over feature slices and smooth tanh scaling
    so rotation angles are well-conditioned in [-pi, pi].

    Args:
        x: Tensor of shape (..., d_in)
        n_qubits: Number of quantum wires

    Returns:
        Tensor of shape (..., n_qubits)
    """
    d = x.shape[-1]
    if d == n_qubits:
        return math.pi * torch.tanh(x)

    # Chunk or pool x into n_qubits bins
    # Reshape last dim into (n_qubits, -1) if divisible, or use adaptive 1D pooling
    orig_shape = x.shape[:-1]
    flat_x = x.reshape(-1, 1, d)  # (B, 1, d)
    pooled = F.adaptive_avg_pool1d(flat_x, output_size=n_qubits)  # (B, 1, n_qubits)
    z = pooled.squeeze(1).reshape(*orig_shape, n_qubits)
    return math.pi * torch.tanh(z)

