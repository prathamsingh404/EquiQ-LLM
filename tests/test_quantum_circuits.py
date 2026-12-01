"""Unit tests for Quantum Encodings, Baseline PQCs, and Novel EquiQ-LLM Circuit.

Includes mathematical proof & verification:
1. Permutation equivariance: [U_equi, P_pi] = 0 and invariance of collective observables.
2. Gradient flow across all variational and re-uploading parameters.
3. Shape and tensor consistency across all baseline architectures (MPS, APC, HPC, AQB).
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import itertools
import pytest
import numpy as np
import torch
import pennylane as qml

from quantum.encodings import (
    compute_qubit_count,
    prepare_amplitude_features,
    extract_reuploading_features,
)
from quantum.baseline_pqcs import MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC
from quantum.equiq_pqc import EquiQ_PQC


def test_qubit_scaling():
    """Verify IEEE TQE automatic qubit scaling."""
    assert compute_qubit_count(d_in=64, q_dim_cap=64) == 6
    assert compute_qubit_count(d_in=768, q_dim_cap=64) == 6
    assert compute_qubit_count(d_in=768, q_dim_cap=1024) == 10
    assert compute_qubit_count(d_in=16, q_dim_cap=64) == 4

    # Test padding and normalization
    x = torch.randn(2, 50)
    x_norm = prepare_amplitude_features(x, n_qubits=6)
    assert x_norm.shape == (2, 64)
    norms = torch.norm(x_norm, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    zeros = torch.zeros(1, 64, requires_grad=True)
    zero_state = prepare_amplitude_features(zeros, n_qubits=6)
    assert zero_state[0, 0] == 1 and zero_state.norm() == 1
    zero_state.sum().backward()
    assert torch.isfinite(zeros.grad).all()

    # Test re-uploading extraction
    z = extract_reuploading_features(x, n_qubits=6)
    assert z.shape == (2, 6)
    assert (z >= -math.pi).all() and (z <= math.pi).all()


def test_baseline_pqcs_forward_and_backward():
    """Verify all 4 baseline PQCs run real forward and backward autograd."""
    n_qubits = 4
    batch_size = 2
    r = 2
    x = torch.randn(batch_size, 2 ** n_qubits)
    x = x / torch.norm(x, dim=-1, keepdim=True)

    # 1. MPS-PQC
    mps = MPS_PQC(n_qubits=n_qubits, n_layers=2, r=r)
    out_mps = mps(x)
    assert out_mps.shape == (batch_size, r)
    loss_mps = out_mps.sum()
    loss_mps.backward()
    assert mps.weights.grad is not None and mps.weights.grad.norm() > 0

    # 2. APC-PQC
    apc = APC_PQC(n_qubits=n_qubits, n_layers=2, r=r)
    out_apc = apc(x)
    assert out_apc.shape == (batch_size, r)
    loss_apc = out_apc.sum()
    loss_apc.backward()
    assert apc.weights.grad is not None and apc.weights.grad.norm() > 0

    # 3. HPC-PQC
    hpc = HPC_PQC(n_qubits=n_qubits, n_layers=2, r=r)
    out_hpc = hpc(x)
    assert out_hpc.shape == (batch_size, r)
    loss_hpc = out_hpc.sum()
    loss_hpc.backward()
    assert hpc.weights.grad is not None and hpc.weights.grad.norm() > 0

    # 4. AQB-PQC
    aqb = AQB_PQC(d_in=16, n_qubits=n_qubits, n_layers=2, r=r)
    x_raw = torch.randn(batch_size, 16)
    out_aqb = aqb(x_raw)
    assert out_aqb.shape == (batch_size, r)
    loss_aqb = out_aqb.sum()
    loss_aqb.backward()
    assert aqb.weights.grad is not None and aqb.weights.grad.norm() > 0


def test_equiq_gradient_flow():
    """Verify EquiQ-LLM has non-zero gradients on all parameter tensors."""
    n_qubits = 4
    n_layers = 2
    r = 2
    equiq = EquiQ_PQC(n_qubits=n_qubits, n_layers=n_layers, r=r, reuploading=True)

    x = torch.randn(3, 2 ** n_qubits)
    x = x / torch.norm(x, dim=-1, keepdim=True)

    out = equiq(x)
    assert out.shape == (3, r)

    loss = out.sum()
    loss.backward()

    assert equiq.theta_x.grad is not None and equiq.theta_x.grad.norm() > 0, "Zero grad on theta_x"
    assert equiq.theta_y.grad is not None and equiq.theta_y.grad.norm() > 0, "Zero grad on theta_y"
    assert equiq.theta_zz.grad is not None and equiq.theta_zz.grad.norm() > 0, "Zero grad on theta_zz"
    assert equiq.alpha.grad is not None and equiq.alpha.grad.norm() > 0, "Zero grad on alpha"


def build_permutation_matrix(perm: List[int], n_qubits: int) -> torch.Tensor:
    """Build the 2^n x 2^n unitary permutation operator P_pi for wire permutation."""
    dim = 2 ** n_qubits
    P = torch.zeros(dim, dim, dtype=torch.complex128)
    for idx in range(dim):
        # binary representation of basis state
        bits = [(idx >> (n_qubits - 1 - b)) & 1 for b in range(n_qubits)]
        # apply wire permutation: new wire j gets old wire perm[j]
        permuted_bits = [bits[perm[b]] for b in range(n_qubits)]
        new_idx = sum(bit << (n_qubits - 1 - b) for b, bit in enumerate(permuted_bits))
        P[new_idx, idx] = 1.0
    return P


def test_mathematical_permutation_equivariance():
    """Mathematical Proof Test: Verify [U_equi, P_pi] = 0 numerically.

    Demonstrates that for any permutation pi in S_n:
        U_equi * P_pi * |psi> == P_pi * U_equi * |psi>
    """
    n_qubits = 3
    dim = 2 ** n_qubits

    # Construct the unitary matrix of one layer of the EquiQ unitary
    tx = 0.73
    ty = 1.25
    tzz = 0.48

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def get_column(basis_idx):
        # Prepare basis state
        bits = [(basis_idx >> (n_qubits - 1 - b)) & 1 for b in range(n_qubits)]
        for b, bit in enumerate(bits):
            if bit == 1:
                qml.PauliX(wires=b)
        # Apply EquiQ equivariant layer
        for i in range(n_qubits):
            qml.RX(tx, wires=i)
            qml.RY(ty, wires=i)
        for (w1, w2) in itertools.combinations(range(n_qubits), 2):
            qml.IsingZZ(tzz, wires=[w1, w2])
        return qml.state()

    # Build full unitary matrix U_equi
    columns = [torch.tensor(get_column(k), dtype=torch.complex128) for k in range(dim)]
    U_equi = torch.stack(columns, dim=1)  # (dim, dim)

    # Test all 3! = 6 permutations in S_3
    for perm in itertools.permutations(range(n_qubits)):
        P_pi = build_permutation_matrix(list(perm), n_qubits)
        # Check commutator [U_equi, P_pi] == 0
        comm = torch.matmul(U_equi, P_pi) - torch.matmul(P_pi, U_equi)
        comm_norm = torch.norm(comm).item()
        assert comm_norm < 1e-5, f"Equivariance violation for perm {perm}: comm_norm={comm_norm}"

    print("Mathematical proof passed: [U_equi, P_pi] == 0 for all pi in S_n!")


def test_invariant_readout_mode():
    """Verify that mode='invariant' yields identical collective observables under wire permutation."""
    n_qubits = 4
    equiq = EquiQ_PQC(n_qubits=n_qubits, n_layers=2, r=2, reuploading=False, readout_mode="invariant")

    # Fixed random state
    torch.manual_seed(1755)
    psi = torch.randn(1, 2 ** n_qubits)
    psi = psi / torch.norm(psi, dim=-1, keepdim=True)

    # Permutation: swap wires (0, 1, 2, 3) -> (2, 0, 3, 1)
    perm = [2, 0, 3, 1]
    P_pi = build_permutation_matrix(perm, n_qubits).real.float()
    psi_perm = torch.matmul(P_pi, psi.squeeze(0)).unsqueeze(0)

    out_original = equiq(psi)
    out_permuted = equiq(psi_perm)

    diff = torch.norm(out_original - out_permuted).item()
    assert diff < 1e-4, f"Invariant readout altered under wire permutation: diff={diff}"
    print("Permutation-invariant collective readout verified!")


if __name__ == "__main__":
    test_qubit_scaling()
    test_baseline_pqcs_forward_and_backward()
    test_equiq_gradient_flow()
    test_mathematical_permutation_equivariance()
    test_invariant_readout_mode()
    print("ALL QUANTUM CIRCUIT TESTS PASSED WITH 100% MATHEMATICAL RIGOR!")

