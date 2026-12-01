"""Master Benchmark Execution Script for EquiQ-LLM and Baselines.

Trains and evaluates all 7 models under identical seed (SEED = 1755),
identical train/val/test splits, and identical rank bottleneck (r = 2, L = 4):
1. Classical-LoRA (r = 2)
2. Classical-MLP-Adapter (r = 2)
3. QCHFT-MPS (1D staircase baseline)
4. QCHFT-APC (Brick-wall baseline)
5. QCHFT-HPC (Hierarchical all-to-all baseline)
6. QCHFT-AQB (Angle bottleneck baseline)
7. EquiQ-LLM (Novel S_n-Equivariant + Interleaved Data Re-Uploading)

Outputs:
- results/benchmark_summary.csv
- results/benchmark_summary.json
- results/plots/benchmark_r2_comparison.png
- results/plots/benchmark_mae_rmse.png
- results/plots/parameter_efficiency_frontier.png
- results/plots/training_loss_curves.png
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
from typing import Any, Dict
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from data_pipeline.iot_dataset import load_iot_dataloaders
from models.llm_injector import EquiQModelWrapper
from training.trainer import Trainer, evaluate_model


BENCHMARK_MODELS = [
    {"name": "Classical-LoRA", "adapter_type": "lora"},
    {"name": "Classical-MLP-Adapter", "adapter_type": "mlp"},
    {"name": "QCHFT-MPS", "adapter_type": "mps_pqc"},
    {"name": "QCHFT-APC", "adapter_type": "apc_pqc"},
    {"name": "QCHFT-HPC", "adapter_type": "hpc_pqc"},
    {"name": "QCHFT-AQB", "adapter_type": "aqb_pqc"},
    {"name": "EquiQ-LLM", "adapter_type": "equiq_llm"},
]


def run_full_benchmark(
    dataset_size: int = 120,
    batch_size: int = 4,
    num_epochs: int = 2,
    lr: float = 5e-4,
    seed: int = 1755,
    output_dir: str = "results",
    checkpoints_dir: str = "checkpoints",
):
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 75)
    print("  Master 7-Model Benchmark Execution: Multi-Tier IoT Resource Allocation")
    print(f"  Fixed Seed: {seed} | Rank r: 2 | Layers L: 4 | Backbone: EleutherAI/gpt-neo-125m")
    print("=" * 75)

    # 1. Load DataLoaders
    train_loader, val_loader, test_loader, tokenizer = load_iot_dataloaders(
        dataset_size=dataset_size,
        batch_size=batch_size,
        max_length=128,
        tokenizer_name="EleutherAI/gpt-neo-125m",
        seed=seed,
    )

    # Density matrices scale as 4**n per token. Keep noisy evaluation batches small.
    noisy_test_loader = DataLoader(test_loader.dataset, batch_size=1, shuffle=False)

    all_results = []
    training_histories = {}

    for cfg in BENCHMARK_MODELS:
        m_name = cfg["name"]
        adapter_type = cfg["adapter_type"]

        print(f"\n[Benchmarking {m_name}] Initializing model with adapter: {adapter_type}...")
        torch.manual_seed(seed)
        train_loader.generator.manual_seed(seed)
        model = EquiQModelWrapper(
            backbone_name="EleutherAI/gpt-neo-125m",
            adapter_type=adapter_type,
            target_modules=("q_proj", "v_proj"),
            inject_top_k=2,
            lora_r=2,
            lora_alpha=1.0,
            num_qlayers=4,
            q_dim_cap=64,
            readout_mode="rank_last_r",
            task="iot_resource_allocation",
        )

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=lr,
            num_epochs=num_epochs,
            tolerance=5.0,
            checkpoint_dir=checkpoints_dir,
            model_name=m_name.lower().replace("-", "_"),
        )

        report = trainer.train()
        training_histories[m_name] = trainer.history

        # Noisy evaluation (at p = 0.01 for quantum models)
        if adapter_type not in ("lora", "mlp"):
            # Re-evaluate with noise enabled
            device = trainer.device
            noisy_model = EquiQModelWrapper(
                backbone_name="EleutherAI/gpt-neo-125m",
                adapter_type=adapter_type,
                target_modules=("q_proj", "v_proj"),
                inject_top_k=2,
                lora_r=2,
                lora_alpha=1.0,
                num_qlayers=4,
                q_dim_cap=64,
                readout_mode="rank_last_r",
                noise_p=0.01,
                task="iot_resource_allocation",
            ).to(device)

            # Trainer restores the best validation checkpoint before the clean test.
            noisy_model.load_state_dict(model.state_dict())
            noisy_metrics, _, _ = evaluate_model(noisy_model, noisy_test_loader, device, tolerance=5.0)
            clean_mae = report["test_mae"]
            noisy_mae = noisy_metrics["mae"]
            noisy_retention = max(0.0, 100.0 * (1.0 - abs(noisy_mae - clean_mae) / (clean_mae + 1e-4)))
            del noisy_model
        else:
            noisy_retention = 100.0  # Classical baseline immunity to quantum decoherence

        report["noisy_retention_pct"] = noisy_retention
        all_results.append(report)

    # 2. Save CSV and JSON
    df_results = pd.DataFrame(all_results)
    csv_path = os.path.join(output_dir, "benchmark_summary.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n[Saved] CSV benchmark summary saved to: {csv_path}")

    json_path = os.path.join(output_dir, "benchmark_summary.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[Saved] JSON benchmark summary saved to: {json_path}")

    # 3. Generate Publication Plots
    generate_all_benchmark_plots(df_results, training_histories, plots_dir)

    print("\n" + "=" * 75)
    print("  BENCHMARK SUMMARY LEADERBOARD")
    print("=" * 75)
    display_cols = ["model_name", "test_r2", "test_mae", "test_accuracy_pct", "quantum_params", "total_trainable_params"]
    print(df_results[display_cols].to_string(index=False))
    print("=" * 75)

    return df_results


def generate_all_benchmark_plots(
    df: pd.DataFrame,
    histories: Dict[str, Any],
    plots_dir: str,
):
    """Generate all 4 publication-grade comparison figures."""
    colors = ["#757575", "#BDBDBD", "#42A5F5", "#26A69A", "#FF7043", "#AB47BC", "#2E7D32"]

    # Plot 1: Test R2 Comparison
    plt.figure(figsize=(10, 5), dpi=300)
    bars = plt.bar(df["model_name"], df["test_r2"], color=colors, edgecolor="black", width=0.6)
    plt.title("Test R² Score Comparison (Multi-Tier IoT Allocation)", fontsize=13, fontweight="bold", pad=12)
    plt.ylabel("Test R² Score (Higher is Better)", fontsize=11)
    plt.xticks(rotation=20, ha="right", fontsize=10.5)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "benchmark_r2_comparison.png"))
    plt.close()

    # Plot 2: Test MAE & RMSE
    plt.figure(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(df))
    width = 0.35
    plt.bar(x - width / 2, df["test_mae"], width, label="Test MAE (%)", color="#1976D2")
    plt.bar(x + width / 2, df["test_rmse"], width, label="Test RMSE (%)", color="#FF7043")
    plt.title("Error Metrics (MAE & RMSE in % Allocation)", fontsize=13, fontweight="bold", pad=12)
    plt.ylabel("Error (%) (Lower is Better)", fontsize=11)
    plt.xticks(x, df["model_name"], rotation=20, ha="right", fontsize=10.5)
    plt.legend(fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "benchmark_mae_rmse.png"))
    plt.close()

    # Plot 3: Parameter Efficiency Frontier (Quantum Params vs R2)
    plt.figure(figsize=(9, 5.5), dpi=300)
    q_models = df[df["quantum_params"] > 0]
    for _, row in q_models.iterrows():
        plt.scatter(
            row["quantum_params"],
            row["test_r2"],
            s=180,
            label=f"{row['model_name']} ({row['quantum_params']} θ)",
            edgecolors="black",
        )
        plt.annotate(
            row["model_name"],
            (row["quantum_params"], row["test_r2"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    plt.title("Quantum Parameter Efficiency Frontier (Accuracy vs Quantum Cost)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Trainable Quantum Parameters (θ)", fontsize=11)
    plt.ylabel("Test R² Score", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "parameter_efficiency_frontier.png"))
    plt.close()

    # Plot 4: Training Loss Curves
    plt.figure(figsize=(10, 5.5), dpi=300)
    for name, hist in histories.items():
        plt.plot(range(1, len(hist["train_loss"]) + 1), hist["train_loss"], marker="o", label=name)
    plt.title("Training Loss Convergence Across All 7 Models", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Training MSE Loss", fontsize=11)
    plt.legend(fontsize=9.5, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "training_loss_curves.png"))
    plt.close()


if __name__ == "__main__":
    run_full_benchmark(dataset_size=80, batch_size=4, num_epochs=2)

