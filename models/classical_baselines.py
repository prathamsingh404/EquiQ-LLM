"""Classical control adapters for the 3-Control Experimental Protocol:
Control 1: Classical Linear LoRA (r = 2)
Control 2: Parameter-Matched Non-Linear MLP Adapter (r = 2)

Proves whether performance gains arise from genuine quantum entanglement
and equivariant data re-uploading rather than simple classical low-rank non-linearity.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn


class ClassicalLoRAAdapter(nn.Module):
    """Standard Low-Rank Adaptation (LoRA) side-branch with rank r."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        r: int = 2,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.linear_a = nn.Linear(d_in, r, bias=False)
        self.linear_b = nn.Linear(r, d_out, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # LoRA initialization: A ~ Kaiming uniform, B ~ 0
        nn.init.kaiming_uniform_(self.linear_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_in)
        h = self.linear_a(self.dropout(x))  # (..., r)
        out = self.linear_b(h) * self.scaling  # (..., d_out)
        return out

    @property
    def num_parameters(self) -> int:
        return self.linear_a.weight.numel() + self.linear_b.weight.numel()


class ClassicalMLPAdapter(nn.Module):
    """Parameter-matched non-linear bottleneck adapter (Linear -> SiLU -> LayerNorm -> Linear)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        r: int = 2,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.linear_a = nn.Linear(d_in, r, bias=False)
        self.act = nn.SiLU()
        self.ln = nn.LayerNorm(r)
        self.linear_b = nn.Linear(r, d_out, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.linear_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear_a(self.dropout(x))
        h = self.act(h)
        h = self.ln(h)
        out = self.linear_b(h) * self.scaling
        return out

    @property
    def num_parameters(self) -> int:
        count = self.linear_a.weight.numel() + self.linear_b.weight.numel()
        if self.ln.weight is not None:
            count += self.ln.weight.numel() + self.ln.bias.numel()
        return count

