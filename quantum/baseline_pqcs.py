"""Exact implementations of the four IEEE TQE 2026 QCHFT Baseline PQCs:
1. MPS-PQC (Matrix Product State 1D Staircase)
2. APC-PQC (Alternating Pairwise / Brick-Wall)
3. HPC-PQC (Hierarchical Pairwise Contractions, Stage-A + Stage-B)
4. AQB-PQC (Angle Quantum Bottleneck)

Every circuit uses real PennyLane QNodes and real PyTorch autograd.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import pennylane as qml
from .encodings import prepare_amplitude_features
from typing import List, Tuple, Optional


def entangle(wire_a: int, wire_b: int, noise_p: float):
    qml.CNOT(wires=[wire_a, wire_b])
    if noise_p:
        qml.DepolarizingChannel(noise_p, wires=wire_a)
        qml.DepolarizingChannel(noise_p, wires=wire_b)


def readout_noise(n_qubits: int, noise_p: float):
    if noise_p:
        for wire in range(n_qubits):
            qml.BitFlip(noise_p, wires=wire)


def se_block_2q(weights: torch.Tensor, wire_a: int, wire_b: int, noise_p: float = 0.0) -> None:
    """Strongly entangling 2-qubit block with 6 parameters per layer.

    Args:
        weights: Tensor of shape (L, 6)
        wire_a: First qubit wire
        wire_b: Second qubit wire
    """
    n_layers = weights.shape[0]
    for l in range(n_layers):
        qml.Rot(weights[l, 0], weights[l, 1], weights[l, 2], wires=wire_a)
        qml.Rot(weights[l, 3], weights[l, 4], weights[l, 5], wires=wire_b)
        entangle(wire_a, wire_b, noise_p)


class MPS_PQC(nn.Module):
    """MPS-PQC: Matrix Product State 1D Staircase Topology.

    Applies N = n - 1 sequential 2-qubit blocks on adjacent wires (0,1), (1,2)...
    Total parameters = (n - 1) * 6 * L.
    Measures Pauli-Z on last r qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        r: int = 2,
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.r = min(r, n_qubits)
        self.n_blocks = n_qubits - 1

        init_weights = torch.empty(self.n_blocks, n_layers, 6, dtype=torch.float32).uniform_(0.0, 2 * math.pi)
        self.weights = nn.Parameter(init_weights)

        self.dev = qml.device("default.mixed" if noise_p else "default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _circuit(inputs, weights):
            qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True, pad_with=0.0)
            for b in range(self.n_blocks):
                se_block_2q(weights[b], b, b + 1, noise_p)
            readout_noise(n_qubits, noise_p)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits - self.r, n_qubits)]

        self._circuit = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expvals = self._circuit(prepare_amplitude_features(x, self.n_qubits), self.weights)
        return torch.stack(expvals, dim=-1).to(dtype=x.dtype)

    @property
    def num_quantum_parameters(self) -> int:
        return self.weights.numel()


class APC_PQC(nn.Module):
    """APC-PQC: Alternating Pairwise / Brick-Wall Topology.

    Applies alternating even-odd pairwise sweeps across adjacent wires.
    Measures Pauli-Z on last r qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        r: int = 2,
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.r = min(r, n_qubits)

        self.even_pairs = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
        self.odd_pairs = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
        self.total_pairs_per_layer = len(self.even_pairs) + len(self.odd_pairs)

        init_weights = torch.empty(n_layers, self.total_pairs_per_layer, 6, dtype=torch.float32).uniform_(0.0, 2 * math.pi)
        self.weights = nn.Parameter(init_weights)

        self.dev = qml.device("default.mixed" if noise_p else "default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _circuit(inputs, weights):
            qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True, pad_with=0.0)
            for l in range(n_layers):
                p_idx = 0
                for (w1, w2) in self.even_pairs:
                    qml.Rot(weights[l, p_idx, 0], weights[l, p_idx, 1], weights[l, p_idx, 2], wires=w1)
                    qml.Rot(weights[l, p_idx, 3], weights[l, p_idx, 4], weights[l, p_idx, 5], wires=w2)
                    entangle(w1, w2, noise_p)
                    p_idx += 1
                for (w1, w2) in self.odd_pairs:
                    qml.Rot(weights[l, p_idx, 0], weights[l, p_idx, 1], weights[l, p_idx, 2], wires=w1)
                    qml.Rot(weights[l, p_idx, 3], weights[l, p_idx, 4], weights[l, p_idx, 5], wires=w2)
                    entangle(w1, w2, noise_p)
                    p_idx += 1
            readout_noise(n_qubits, noise_p)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits - self.r, n_qubits)]

        self._circuit = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expvals = self._circuit(prepare_amplitude_features(x, self.n_qubits), self.weights)
        return torch.stack(expvals, dim=-1).to(dtype=x.dtype)

    @property
    def num_quantum_parameters(self) -> int:
        return self.weights.numel()


class HPC_PQC(nn.Module):
    """HPC-PQC: Hierarchical Pairwise Contractions Topology.

    Stage-A: floor(n/2) non-overlapping adjacent 2-qubit blocks.
    Stage-B: All-to-all binom(n, 2) pairwise contractions ordered by wire distance.
    Total blocks: N = floor(n/2) + binom(n, 2).
    Total parameters = N * 6 * L.
    Measures Pauli-Z on last r qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        r: int = 2,
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.r = min(r, n_qubits)

        self.stage_a_pairs = [(2 * i, 2 * i + 1) for i in range(n_qubits // 2)]
        self.stage_b_pairs = []
        for g in range(1, n_qubits):
            for i in range(n_qubits - g):
                self.stage_b_pairs.append((i, i + g))

        self.all_pairs = self.stage_a_pairs + self.stage_b_pairs
        self.n_blocks = len(self.all_pairs)

        init_weights = torch.empty(self.n_blocks, n_layers, 6, dtype=torch.float32).uniform_(0.0, 2 * math.pi)
        self.weights = nn.Parameter(init_weights)

        self.dev = qml.device("default.mixed" if noise_p else "default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _circuit(inputs, weights):
            qml.AmplitudeEmbedding(features=inputs, wires=range(n_qubits), normalize=True, pad_with=0.0)
            for b, (w1, w2) in enumerate(self.all_pairs):
                se_block_2q(weights[b], w1, w2, noise_p)
            readout_noise(n_qubits, noise_p)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits - self.r, n_qubits)]

        self._circuit = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expvals = self._circuit(prepare_amplitude_features(x, self.n_qubits), self.weights)
        return torch.stack(expvals, dim=-1).to(dtype=x.dtype)

    @property
    def num_quantum_parameters(self) -> int:
        return self.weights.numel()


class AQB_PQC(nn.Module):
    """AQB-PQC: Angle Quantum Bottleneck.

    Classical Linear_A(d_in -> n) -> AngleEmbedding -> StronglyEntanglingLayers ->
    Measures all n qubits (m = n outcomes) -> Classical Linear_B(n -> r).
    """

    def __init__(
        self,
        d_in: int,
        n_qubits: int,
        n_layers: int = 4,
        r: int = 2,
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.d_in = d_in
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.r = r

        self.linear_a = nn.Linear(d_in, n_qubits, bias=False)
        nn.init.kaiming_uniform_(self.linear_a.weight, a=math.sqrt(5))

        self.linear_b = nn.Linear(n_qubits, r, bias=False)
        nn.init.normal_(self.linear_b.weight, mean=0.0, std=0.05)

        init_weights = torch.empty(n_layers, n_qubits, 3, dtype=torch.float32).uniform_(0.0, 2 * math.pi)
        self.weights = nn.Parameter(init_weights)

        self.dev = qml.device("default.mixed" if noise_p else "default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _circuit(angles, weights):
            qml.AngleEmbedding(features=angles, wires=range(n_qubits), rotation="Y")
            if noise_p:
                # Match the Rot/CNOT order and default ranges of StronglyEntanglingLayers.
                for layer in range(n_layers):
                    for wire in range(n_qubits):
                        qml.Rot(*weights[layer, wire], wires=wire)
                    distance = 1 + layer % (n_qubits - 1)
                    for wire in range(n_qubits):
                        entangle(wire, (wire + distance) % n_qubits, noise_p)
            else:
                qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            readout_noise(n_qubits, noise_p)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self._circuit = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = math.pi * torch.tanh(self.linear_a(x))
        expvals = self._circuit(angles, self.weights)
        meas = torch.stack(expvals, dim=-1).to(dtype=x.dtype)
        out = self.linear_b(meas)
        return out

    @property
    def num_quantum_parameters(self) -> int:
        return self.weights.numel()
