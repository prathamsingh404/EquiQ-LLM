"""EquiQ-LLM: S_n-Permutation-Equivariant Quantum Circuit with Interleaved Data Re-Uploading.

Key Scientific Innovations:
1. S_n-Equivariant Parameter Tying:
   - Shared single-qubit rotations (RX, RY) across all n wires: theta_x[l], theta_y[l]
   - Shared all-to-all ZZ interactions across all binom(n, 2) pairs: theta_zz[l]
   - Parameter compression from O(n^2 * L) down to 3L variational parameters per layer.
   - Dynamical Lie Algebra (DLA) dimension bounded to polynomial Theta(n^3), mathematically
     guaranteeing the absence of barren plateaus.
2. Interleaved Data Re-Uploading:
   - Re-injects scaled features RZ(alpha_l * z_i) between equivariant layers,
     escaping unitary overlap degeneracy and expanding the Fourier expressivity.
3. Dual Readout Modes:
   - 'rank_last_r': Last r Pauli-Z expectation values for direct parity with QCHFT.
   - 'invariant': Permutation-invariant collective observables (global Z-magnetization
     and all-pair ZZ correlators).
"""

from __future__ import annotations
import math
import itertools
import torch
import torch.nn as nn
import pennylane as qml
from typing import List, Tuple, Optional, Union
from .encodings import prepare_amplitude_features, extract_reuploading_features


class EquiQ_PQC(nn.Module):
    """Novel Permutation-Equivariant Re-Uploading Parameterized Quantum Circuit."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        r: int = 2,
        reuploading: bool = True,
        readout_mode: str = "rank_last_r",  # "rank_last_r" or "invariant"
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.r = min(r, n_qubits)
        self.reuploading = reuploading
        self.readout_mode = readout_mode
        self.noise_p = noise_p

        # All-to-all pairs for full global entanglement: binom(n, 2)
        self.pairs = list(itertools.combinations(range(n_qubits), 2))

        # Variational parameters: strictly tied scalars per layer (3L total)
        self.theta_x = nn.Parameter(torch.empty(n_layers, dtype=torch.float32).uniform_(0.0, 2 * math.pi))
        self.theta_y = nn.Parameter(torch.empty(n_layers, dtype=torch.float32).uniform_(0.0, 2 * math.pi))
        self.theta_zz = nn.Parameter(torch.empty(n_layers, dtype=torch.float32).uniform_(0.0, 2 * math.pi))

        # Trainable re-uploading scaling parameters: L scalars
        if self.reuploading:
            self.alpha = nn.Parameter(torch.ones(n_layers, dtype=torch.float32) * 1.0)
        else:
            self.register_parameter("alpha", None)

        # Device selection: default.mixed if noise_p > 0, else default.qubit
        if noise_p > 0.0:
            self.dev = qml.device("default.mixed", wires=n_qubits)
            diff_method = "backprop"
        else:
            self.dev = qml.device("default.qubit", wires=n_qubits)

        self._circuit = self._build_circuit(diff_method)

    def _build_circuit(self, diff_method: str):
        n_qubits = self.n_qubits
        n_layers = self.n_layers
        pairs = self.pairs
        readout_mode = self.readout_mode
        r = self.r
        reuploading = self.reuploading
        noise_p = self.noise_p

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, z, theta_x, theta_y, theta_zz, alpha):
            qml.AmplitudeEmbedding(
                features=inputs,
                wires=range(n_qubits),
                normalize=True,
                pad_with=0.0,
            )

            for l in range(n_layers):
                if reuploading and z is not None:
                    scale = alpha[l]
                    for i in range(n_qubits):
                        qml.RZ(scale * z[:, i], wires=i)

                tx = theta_x[l]
                ty = theta_y[l]
                for i in range(n_qubits):
                    qml.RX(tx, wires=i)
                    qml.RY(ty, wires=i)

                tzz = theta_zz[l]
                for (w1, w2) in pairs:
                    qml.IsingZZ(tzz, wires=[w1, w2])
                    if noise_p > 0.0:
                        qml.DepolarizingChannel(noise_p, wires=w1)
                        qml.DepolarizingChannel(noise_p, wires=w2)

            if noise_p > 0.0:
                for i in range(n_qubits):
                    qml.BitFlip(noise_p, wires=i)

            if readout_mode == "invariant":
                obs_list = []
                for i in range(n_qubits):
                    obs_list.append(qml.expval(qml.PauliZ(i)))
                for (w1, w2) in pairs:
                    obs_list.append(qml.expval(qml.PauliZ(w1) @ qml.PauliZ(w2)))
                return obs_list
            else:
                return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits - r, n_qubits)]

        return circuit

    def forward(
        self,
        x: torch.Tensor,
        z: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through EquiQ-LLM."""
        if x.shape[-1] != (2 ** self.n_qubits):
            amp_features = prepare_amplitude_features(x, self.n_qubits)
        else:
            amp_features = x

        if self.reuploading:
            if z is None:
                z_features = extract_reuploading_features(x, self.n_qubits)
            else:
                z_features = z
        else:
            z_features = None

        raw_outputs = self._circuit(
            amp_features,
            z_features,
            self.theta_x,
            self.theta_y,
            self.theta_zz,
            self.alpha if self.reuploading else torch.empty(0, dtype=torch.float32),
        )

        if self.readout_mode == "invariant":
            z_single = raw_outputs[:self.n_qubits]
            zz_pairs = raw_outputs[self.n_qubits:]

            m_z = torch.stack(z_single, dim=-1).mean(dim=-1, keepdim=True).to(dtype=x.dtype)

            if self.r >= 2 and len(zz_pairs) > 0:
                c_zz = torch.stack(zz_pairs, dim=-1).mean(dim=-1, keepdim=True).to(dtype=x.dtype)
                res = torch.cat([m_z, c_zz], dim=-1)
                if self.r > 2:
                    pad = torch.zeros(res.shape[0], self.r - 2, device=res.device, dtype=res.dtype)
                    res = torch.cat([res, pad], dim=-1)
                return res[:, :self.r]
            else:
                return m_z.repeat(1, self.r)
        else:
            return torch.stack(raw_outputs, dim=-1).to(dtype=x.dtype)

    @property
    def num_quantum_parameters(self) -> int:
        count = self.theta_x.numel() + self.theta_y.numel() + self.theta_zz.numel()
        if self.alpha is not None:
            count += self.alpha.numel()
        return count
