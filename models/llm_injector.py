"""LLM Backbone Injector and Model Wrapper for EquiQ-LLM.

Freezes 100% of base causal LM backbone parameters (EleutherAI/gpt-neo-125m,
pythia-160m) and dynamically injects HybridQuantumLoRALayer into target
attention projection modules (q_proj, v_proj) of top-K layers.
Includes regression and classification task heads and parameter accounting.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from transformers import AutoModelForCausalLM, AutoConfig

from .hybrid_adapter import HybridQuantumLoRALayer


class IoTRegressionHead(nn.Module):
    """Predicts continuous resource allocation percentage in [0.0, 100.0]%."""

    def __init__(self, hidden_size: int, inner_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, inner_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(inner_dim, 1),
            nn.Sigmoid(),  # Maps to [0.0, 1.0]
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, hidden_size)
        return self.net(h).squeeze(-1) * 100.0  # Scale to [0.0, 100.0]


class IoTClassificationHead(nn.Module):
    """Predicts discrete tier offload decision (4 classes) or SST-2 sentiment (2 classes)."""

    def __init__(self, hidden_size: int, num_classes: int = 4, dropout: float = 0.05):
        super().__init__()
        self.drop = nn.Dropout(p=dropout)
        self.linear = nn.Linear(hidden_size, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(self.drop(h))


class EquiQModelWrapper(nn.Module):
    """End-to-end model combining frozen LLM backbone, injected adapters, and task head."""

    def __init__(
        self,
        backbone_name: str = "EleutherAI/gpt-neo-125m",
        adapter_type: str = "equiq_llm",
        target_modules: Tuple[str, ...] = ("q_proj", "v_proj"),
        inject_top_k: int = 2,
        lora_r: int = 2,
        lora_alpha: float = 1.0,
        num_qlayers: int = 4,
        q_dim_cap: int = 64,
        readout_mode: str = "rank_last_r",
        noise_p: float = 0.0,
        task: str = "iot_resource_allocation",
        num_classes: int = 4,
        device_map: Optional[str] = None,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.adapter_type = adapter_type
        self.target_modules = target_modules
        self.inject_top_k = inject_top_k
        self.task = task

        # Load Pretrained Backbone
        try:
            self.backbone = AutoModelForCausalLM.from_pretrained(backbone_name)
        except Exception:
            # Fallback to local or gpt-neo-125m
            self.backbone = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-neo-125m")

        # Freeze 100% of backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.hidden_size = self.backbone.config.hidden_size

        # Inject adapters
        self.injected_layers: List[HybridQuantumLoRALayer] = []
        self._inject_adapters(
            adapter_type=adapter_type,
            target_modules=target_modules,
            inject_top_k=inject_top_k,
            r=lora_r,
            lora_alpha=lora_alpha,
            num_qlayers=num_qlayers,
            q_dim_cap=q_dim_cap,
            readout_mode=readout_mode,
            noise_p=noise_p,
        )

        # Task Heads
        if task == "iot_resource_allocation":
            self.task_head = IoTRegressionHead(self.hidden_size)
            self.tier_head = IoTClassificationHead(self.hidden_size, num_classes=4)
        else:
            self.task_head = IoTClassificationHead(self.hidden_size, num_classes=num_classes)
            self.tier_head = None

    def _inject_adapters(
        self,
        adapter_type: str,
        target_modules: Tuple[str, ...],
        inject_top_k: int,
        r: int,
        lora_alpha: float,
        num_qlayers: int,
        q_dim_cap: int,
        readout_mode: str,
        noise_p: float,
    ):
        """Locates target Linear projections in top-K blocks and replaces them with HybridQuantumLoRALayer."""
        # Find transformer block layers
        if hasattr(self.backbone, "transformer") and hasattr(self.backbone.transformer, "h"):
            layers = self.backbone.transformer.h
        elif hasattr(self.backbone, "gpt_neox") and hasattr(self.backbone.gpt_neox, "layers"):
            layers = self.backbone.gpt_neox.layers
        elif hasattr(self.backbone, "model") and hasattr(self.backbone.model, "layers"):
            layers = self.backbone.model.layers
        else:
            # Generic fallback: search named modules
            layers = None

        if layers is not None:
            n_layers = len(layers)
            start_idx = 0 if inject_top_k < 0 else max(0, n_layers - inject_top_k)
            target_layer_indices = set(range(start_idx, n_layers))
        else:
            target_layer_indices = None

        for name, module in self.backbone.named_modules():
            # Check if this module belongs to target top-K layers
            in_top_k = True
            if target_layer_indices is not None:
                # E.g., 'transformer.h.10.attn...'
                parts = name.split(".")
                for p in parts:
                    if p.isdigit():
                        if int(p) not in target_layer_indices:
                            in_top_k = False
                        break

            if not in_top_k:
                continue

            for t_mod in target_modules:
                if name.endswith(t_mod) and isinstance(module, nn.Linear):
                    parent_name = name.rsplit(".", 1)[0]
                    attr_name = name.rsplit(".", 1)[1]
                    parent_module = dict(self.backbone.named_modules())[parent_name]

                    # Wrap with HybridQuantumLoRALayer
                    hybrid_layer = HybridQuantumLoRALayer(
                        base_linear=module,
                        adapter_type=adapter_type,
                        r=r,
                        lora_alpha=lora_alpha,
                        num_qlayers=num_qlayers,
                        q_dim_cap=q_dim_cap,
                        readout_mode=readout_mode,
                        noise_p=noise_p,
                    )
                    setattr(parent_module, attr_name, hybrid_layer)
                    self.injected_layers.append(hybrid_layer)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        last_hidden = outputs.hidden_states[-1]  # (B, S, hidden_size)

        # Sequence representation via attention-masked average pooling
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(last_hidden).float()
            sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled_rep = sum_embeddings / sum_mask
        else:
            pooled_rep = last_hidden[:, -1, :]

        # Prediction Head
        pred = self.task_head(pooled_rep)

        res = {"prediction": pred, "pooled_hidden": pooled_rep}
        if self.tier_head is not None:
            tier_logits = self.tier_head(pooled_rep)
            res["tier_logits"] = tier_logits

        return res

    def get_parameter_summary(self) -> Dict[str, Any]:
        """Compute parameter counts and compression statistics."""
        frozen_backbone_params = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)

        quantum_params = sum(layer.num_quantum_parameters for layer in self.injected_layers)

        classical_trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        ) - quantum_params

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        trainable_pct = (trainable_params / max(1, total_params)) * 100.0

        return {
            "adapter_type": self.adapter_type,
            "total_params": total_params,
            "frozen_backbone_params": frozen_backbone_params,
            "classical_trainable_params": classical_trainable_params,
            "quantum_params": quantum_params,
            "total_trainable_params": trainable_params,
            "trainable_percentage": trainable_pct,
            "num_injected_adapters": len(self.injected_layers),
        }

    def print_parameter_table(self):
        summary = self.get_parameter_summary()
        print("=" * 70)
        print(f"  EquiQ-LLM Model Parameter Audit [{summary['adapter_type'].upper()}]")
        print("=" * 70)
        print(f"  Frozen Backbone Parameters:      {summary['frozen_backbone_params']:,}")
        print(f"  Classical Trainable Parameters:  {summary['classical_trainable_params']:,}")
        print(f"  Quantum Circuit Parameters (θ):   {summary['quantum_params']:,}")
        print(f"  Total Trainable Parameters:      {summary['total_trainable_params']:,}")
        print(f"  Trainable Parameter Ratio:       {summary['trainable_percentage']:.4f}%")
        print(f"  Injected Adapter Layers:         {summary['num_injected_adapters']}")
        print("=" * 70)


def inject_adapters_into_llm(
    backbone_name: str = "EleutherAI/gpt-neo-125m",
    adapter_type: str = "equiq_llm",
    config: Optional[Dict[str, Any]] = None,
) -> EquiQModelWrapper:
    """Helper factory for instantiating the full hybrid system."""
    cfg = config or {}
    return EquiQModelWrapper(
        backbone_name=backbone_name,
        adapter_type=adapter_type,
        target_modules=tuple(cfg.get("target_modules", ("q_proj", "v_proj"))),
        inject_top_k=cfg.get("inject_top_k_layers", 2),
        lora_r=cfg.get("lora_r", 2),
        lora_alpha=cfg.get("lora_alpha", 1.0),
        num_qlayers=cfg.get("num_qlayers", 4),
        q_dim_cap=cfg.get("q_dim_cap", 64),
        readout_mode=cfg.get("readout_mode", "rank_last_r"),
        task=cfg.get("task", "iot_resource_allocation"),
    )

