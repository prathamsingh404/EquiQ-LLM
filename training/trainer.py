"""PyTorch Trainer and Evaluation Engine for EquiQ-LLM.

Computes exact evaluation metrics:
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R2 Score
- Tolerance Accuracy (%) within threshold delta = 5.0%
- Gradient variance across first-epoch optimization steps
- Parameter efficiency and wall-clock training throughput
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Tuple, Optional


def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    tolerance: float = 5.0,
) -> Dict[str, float]:
    """Compute regression metrics: MSE, RMSE, MAE, R2, and Tolerance Accuracy."""
    mse = float(np.mean((predictions - targets) ** 2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(predictions - targets)))

    # R2 Score: 1 - SS_res / SS_tot
    ss_tot = float(np.sum((targets - np.mean(targets)) ** 2))
    ss_res = float(np.sum((predictions - targets) ** 2))
    r2 = float(1.0 - (ss_res / max(1e-8, ss_tot)))

    # Tolerance accuracy: % of predictions within +/- tolerance of ground truth
    accurate_count = np.sum(np.abs(predictions - targets) <= tolerance)
    accuracy_pct = float((accurate_count / max(1, len(targets))) * 100.0)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "tolerance_accuracy_pct": accuracy_pct,
    }


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    tolerance: float = 5.0,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Run evaluation over a DataLoader."""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            targets = batch["allocation_target"].cpu().numpy()

            outputs = model(input_ids=input_ids, attention_mask=mask)
            preds = outputs["prediction"].detach().cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(targets)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    metrics = compute_metrics(all_preds, all_targets, tolerance=tolerance)
    return metrics, all_preds, all_targets


class Trainer:
    """End-to-end PyTorch trainer for frozen LLM + quantum/classical adapters."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        num_epochs: int = 3,
        tolerance: float = 5.0,
        checkpoint_dir: str = "checkpoints",
        model_name: str = "model",
        device: Optional[str] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        if num_epochs < 1:
            raise ValueError("num_epochs must be positive")
        self.num_epochs = num_epochs
        self.tolerance = tolerance
        self.checkpoint_dir = checkpoint_dir
        self.model_name = model_name

        os.makedirs(checkpoint_dir, exist_ok=True)

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        # Optimize only trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        self.criterion = nn.MSELoss()

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_r2": [],
            "val_mae": [],
            "epoch_times": [],
            "first_epoch_grads": [],
        }

    def train(self) -> Dict[str, Any]:
        print(f"\n---> Commencing Training for: [{self.model_name.upper()}] on {self.device}")
        best_val_loss = float("inf")
        best_checkpoint_path = os.path.join(self.checkpoint_dir, f"{self.model_name}_best.pt")

        total_start = time.perf_counter()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.perf_counter()
            self.model.train()
            train_losses = []

            for step, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                targets = batch["allocation_target"].to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=mask)
                loss = self.criterion(outputs["prediction"], targets)
                loss.backward()

                # Record first-epoch gradient values for variance diagnostic
                if epoch == 1:
                    grad_norms = []
                    for p in self.model.parameters():
                        if p.requires_grad and p.grad is not None:
                            grad_norms.append(p.grad.detach().norm().item())
                    if grad_norms:
                        self.history["first_epoch_grads"].append(np.mean(grad_norms))

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )

                self.optimizer.step()
                train_losses.append(loss.item())

            epoch_time = time.perf_counter() - epoch_start
            self.history["epoch_times"].append(epoch_time)
            avg_train_loss = float(np.mean(train_losses))
            self.history["train_loss"].append(avg_train_loss)

            # Validation
            val_metrics, _, _ = evaluate_model(
                self.model, self.val_loader, self.device, tolerance=self.tolerance
            )
            self.history["val_loss"].append(val_metrics["mse"])
            self.history["val_r2"].append(val_metrics["r2"])
            self.history["val_mae"].append(val_metrics["mae"])

            print(
                f"  Epoch {epoch}/{self.num_epochs} ({epoch_time:.1f}s) | "
                f"Train MSE: {avg_train_loss:6.2f} | "
                f"Val MSE: {val_metrics['mse']:6.2f} | "
                f"Val MAE: {val_metrics['mae']:5.2f}% | "
                f"Val R²: {val_metrics['r2']:6.3f} | "
                f"Val Acc: {val_metrics['tolerance_accuracy_pct']:5.1f}%"
            )

            if not math.isfinite(val_metrics["mse"]):
                raise ValueError(f"Non-finite validation loss for {self.model_name} at epoch {epoch}")
            if val_metrics["mse"] < best_val_loss:
                best_val_loss = val_metrics["mse"]
                # Save trainable weights only to conserve space
                trainable_state = {
                    name: param.detach().cpu() for name, param in self.model.named_parameters()
                    if param.requires_grad
                }
                torch.save(trainable_state, best_checkpoint_path)

        total_wall_clock = time.perf_counter() - total_start

        # Load best weights for final test evaluation
        if os.path.exists(best_checkpoint_path):
            state = torch.load(best_checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=False)

        test_metrics, test_preds, test_targets = evaluate_model(
            self.model, self.test_loader, self.device, tolerance=self.tolerance
        )

        # First epoch gradient variance
        if self.history["first_epoch_grads"]:
            grad_var = float(np.var(self.history["first_epoch_grads"]))
        else:
            grad_var = 0.0

        summary = self.model.get_parameter_summary()

        final_report = {
            "model_name": self.model_name,
            "adapter_type": summary["adapter_type"],
            "test_mse": test_metrics["mse"],
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
            "test_accuracy_pct": test_metrics["tolerance_accuracy_pct"],
            "quantum_params": summary["quantum_params"],
            "classical_trainable_params": summary["classical_trainable_params"],
            "total_trainable_params": summary["total_trainable_params"],
            "trainable_pct": summary["trainable_percentage"],
            "first_epoch_grad_var": grad_var,
            "mean_epoch_time_sec": float(np.mean(self.history["epoch_times"])),
            "total_wall_clock_sec": total_wall_clock,
            "checkpoint_path": best_checkpoint_path,
        }

        print(f"\n[Finished {self.model_name.upper()}] Test R²: {test_metrics['r2']:.4f} | "
              f"Test MAE: {test_metrics['mae']:.2f}% | Test Acc: {test_metrics['tolerance_accuracy_pct']:.1f}%")

        return final_report

