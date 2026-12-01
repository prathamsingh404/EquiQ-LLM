"""Hybrid Quantum-Classical LoRA Layer wrapping frozen PyTorch Linear modules.

Applies the residual side-branch:
    y = W_frozen(h) + (alpha / r) * W_up( Q_adapter( W_down(h) ) )

Supports all 7 architectures:
- Classical LoRA (r = 2)
- Classical MLP Adapter (r = 2)
- QCHFT-MPS (1D staircase PQC)
- QCHFT-APC (Brick-wall PQC)
- QCHFT-HPC (Hierarchical all-to-all PQC)
- QCHFT-AQB (Angle quantum bottleneck)
- EquiQ-LLM (S_n-Equivariant Re-Uploading PQC)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
from typing import Optional, Union

from quantum.encodings import compute_qubit_count
from quantum.baseline_pqcs import MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC
from quantum.equiq_pqc import EquiQ_PQC
from .classical_baselines import ClassicalLoRAAdapter, ClassicalMLPAdapter


class HybridQuantumLoRALayer(nn.Module):
    """Wraps a frozen Linear layer with a classical or quantum LoRA adapter branch."""

    def __init__(
        self,
        base_linear: nn.Linear,
        adapter_type: str = "equiq_llm",
        r: int = 2,
        lora_alpha: float = 1.0,
        num_qlayers: int = 4,
        q_dim_cap: int = 64,
        readout_mode: str = "rank_last_r",
        noise_p: float = 0.0,
    ):
        super().__init__()
        self.base_linear = base_linear
        # Ensure base linear layer is completely frozen
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.d_in = base_linear.in_features
        self.d_out = base_linear.out_features
        self.adapter_type = adapter_type.lower()
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.q_dim_cap = q_dim_cap
        self.readout_mode = readout_mode

        # Compute required number of qubits n = ceil(log2(min(d_in, q_dim_cap)))
        self.n_qubits = compute_qubit_count(self.d_in, self.r, q_dim_cap=q_dim_cap)
        self.d_block = 2 ** self.n_qubits

        # Classical adapter branches
        if self.adapter_type == "lora":
            self.adapter = ClassicalLoRAAdapter(self.d_in, self.d_out, r=r, alpha=lora_alpha)
            self.proj_in = None
            self.linear_b = None
        elif self.adapter_type == "mlp":
            self.adapter = ClassicalMLPAdapter(self.d_in, self.d_out, r=r, alpha=lora_alpha)
            self.proj_in = None
            self.linear_b = None
        elif self.adapter_type == "aqb_pqc":
            # AQB has its own internal Linear A (d_in -> n) and Linear B (n -> r)
            self.adapter = AQB_PQC(
                d_in=self.d_in,
                n_qubits=self.n_qubits,
                n_layers=num_qlayers,
                r=r,
                noise_p=noise_p,
            )
            self.proj_in = None
            # Project rank r to d_out
            self.linear_b = nn.Linear(r, self.d_out, bias=False)
            nn.init.normal_(self.linear_b.weight, mean=0.0, std=0.02)
        else:
            # Quantum PQC branches (MPS, APC, HPC, EquiQ)
            # Down-projection to d_block = 2^n amplitudes
            if self.d_in != self.d_block:
                self.proj_in = nn.Linear(self.d_in, self.d_block, bias=False)
                nn.init.kaiming_uniform_(self.proj_in.weight, a=math.sqrt(5))
            else:
                self.proj_in = None

            # Quantum Circuit instantiation
            if self.adapter_type == "mps_pqc":
                self.adapter = MPS_PQC(n_qubits=self.n_qubits, n_layers=num_qlayers, r=r, noise_p=noise_p)
            elif self.adapter_type == "apc_pqc":
                self.adapter = APC_PQC(n_qubits=self.n_qubits, n_layers=num_qlayers, r=r, noise_p=noise_p)
            elif self.adapter_type == "hpc_pqc":
                self.adapter = HPC_PQC(n_qubits=self.n_qubits, n_layers=num_qlayers, r=r, noise_p=noise_p)
            elif self.adapter_type in ["equiq_llm", "equiq_pqc"]:
                self.adapter = EquiQ_PQC(
                    n_qubits=self.n_qubits,
                    n_layers=num_qlayers,
                    r=r,
                    reuploading=True,
                    readout_mode=readout_mode,
                    noise_p=noise_p,
                )
            else:
                raise ValueError(f"Unknown adapter type: {self.adapter_type}")

            # Up-projection from rank r bottleneck back to d_out (Linear B)
            self.linear_b = nn.Linear(r, self.d_out, bias=False)
            # Initialize with small normal weights for healthy initial gradient flow
            nn.init.normal_(self.linear_b.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base frozen forward path
        base_out = self.base_linear(x)

        # Adapter forward path
        if self.adapter_type in ["lora", "mlp"]:
            adapt_out = self.adapter(x)
            return base_out + adapt_out

        # Quantum adapters
        orig_shape = x.shape
        # Flatten batch and sequence dims: (B, S, D) -> (B*S, D) or (B, D)
        x_flat = x.reshape(-1, self.d_in)

        if self.adapter_type == "aqb_pqc":
            q_out = self.adapter(x_flat)  # (B*S, r)
            adapt_flat = self.linear_b(q_out) * self.scaling
        else:
            if self.proj_in is not None:
                h_proj = self.proj_in(x_flat)  # (B*S, d_block)
            else:
                h_proj = x_flat

            q_out = self.adapter(h_proj)  # (B*S, r)
            adapt_flat = self.linear_b(q_out) * self.scaling

        adapt_out = adapt_flat.reshape(*orig_shape[:-1], self.d_out)
        return base_out + adapt_out

    @property
    def num_quantum_parameters(self) -> int:
        if hasattr(self.adapter, "num_quantum_parameters"):
            return self.adapter.num_quantum_parameters
        return 0

    @property
    def num_classical_trainable_parameters(self) -> int:
        count = 0
        if self.proj_in is not None:
            count += self.proj_in.weight.numel()
        if self.linear_b is not None:
            count += self.linear_b.weight.numel()
        if self.adapter_type in ["lora", "mlp"]:
            count += self.adapter.num_parameters
        return count

