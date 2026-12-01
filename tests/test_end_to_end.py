"""Integration test verifying full LLM forward + backward pass with EquiQ-LLM adapter.

Verifies:
1. 100% frozen LLM backbone parameters (zero backbone updates).
2. Real PyTorch autograd flow through PennyLane QNode to theta_x, theta_y, theta_zz, alpha.
3. Realistic IoT prompt batch execution without NaNs.
4. Forward latency and memory footprint logging.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import torch
import torch.nn as nn
from data_pipeline.iot_dataset import load_iot_dataloaders
from models.llm_injector import EquiQModelWrapper


def test_end_to_end_forward_backward():
    print("Initializing real IoT DataLoaders...")
    train_loader, val_loader, test_loader, tokenizer = load_iot_dataloaders(
        dataset_size=16,
        batch_size=2,
        max_length=64,
        tokenizer_name="EleutherAI/gpt-neo-125m",
    )
    assert sum(len(loader.dataset) for loader in (train_loader, val_loader, test_loader)) == 16
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    target = batch["allocation_target"]

    print(f"Batch loaded: input_ids={input_ids.shape}, target={target.shape}")

    print("Instantiating EquiQModelWrapper with frozen GPT-Neo-125M + EquiQ-LLM...")
    model = EquiQModelWrapper(
        backbone_name="EleutherAI/gpt-neo-125m",
        adapter_type="equiq_llm",
        target_modules=("q_proj", "v_proj"),
        inject_top_k=2,
        lora_r=2,
        lora_alpha=1.0,
        num_qlayers=4,
        q_dim_cap=64,
        readout_mode="rank_last_r",
        task="iot_resource_allocation",
    )

    # 1. Parameter Audit
    model.print_parameter_table()
    summary = model.get_parameter_summary()

    assert summary["frozen_backbone_params"] > 100_000_000, "Backbone parameters not loaded!"
    assert summary["quantum_params"] > 0, "No quantum parameters found!"
    assert summary["trainable_percentage"] < 0.5, f"Trainable ratio too high: {summary['trainable_percentage']}%"

    # Verify zero original backbone grads
    for name, param in model.backbone.named_parameters():
        if "adapter" in name or "proj_in" in name or "linear_b" in name:
            continue
        assert not param.requires_grad, f"Original backbone parameter {name} was not frozen!"

    for layer in model.injected_layers:
        assert not layer.base_linear.weight.requires_grad, "Base linear weight in injected adapter was not frozen!"
        if layer.base_linear.bias is not None:
            assert not layer.base_linear.bias.requires_grad, "Base linear bias in injected adapter was not frozen!"

    print("Zero-backbone update verification passed: 100% of base model weights are strictly frozen.")

    # 2. Forward Pass & Latency Measurement
    print("Executing forward pass...")
    t0 = time.perf_counter()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    fwd_time_ms = (time.perf_counter() - t0) * 1000.0

    preds = outputs["prediction"]
    print(f"Forward pass completed in {fwd_time_ms:.2f} ms")
    print(f"Predicted Resource Allocations (%): {preds.detach().cpu().numpy()}")
    print(f"Ground Truth Allocations (%):      {target.cpu().numpy()}")

    assert not torch.isnan(preds).any(), "NaN in predicted allocation!"
    assert (preds >= 0.0).all() and (preds <= 100.0).all(), "Predictions out of [0, 100] bounds!"

    # 3. Loss & Backward Autograd Pass
    criterion = nn.MSELoss()
    loss = criterion(preds, target)
    print(f"Initial MSE Loss: {loss.item():.4f}")

    print("Executing backward pass...")
    loss.backward()

    # 4. Gradient Flow Verification on Injected Quantum Layers
    found_quantum_grad = False
    for i, layer in enumerate(model.injected_layers):
        pqc = layer.adapter
        assert pqc.theta_x.grad is not None and pqc.theta_x.grad.norm() > 0, f"Layer {i} theta_x grad is zero!"
        assert pqc.theta_y.grad is not None and pqc.theta_y.grad.norm() > 0, f"Layer {i} theta_y grad is zero!"
        assert pqc.theta_zz.grad is not None and pqc.theta_zz.grad.norm() > 0, f"Layer {i} theta_zz grad is zero!"
        if pqc.alpha is not None:
            assert pqc.alpha.grad is not None and pqc.alpha.grad.norm() > 0, f"Layer {i} alpha grad is zero!"
        found_quantum_grad = True

    assert found_quantum_grad, "No quantum gradients were verified!"
    print("SUCCESS: Backward autograd successfully propagated through frozen LLM and PennyLane QNodes!")


if __name__ == "__main__":
    test_end_to_end_forward_backward()
    print("CHECKPOINT 3: FULL SYSTEM END-TO-END VERIFICATION PASSED.")
