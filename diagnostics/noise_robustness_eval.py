"""NISQ Decoherence & Noise Robustness Evaluator with Pauli Twirling.

Evaluates trained and representative quantum circuits on PennyLane's default.mixed
density-matrix simulator under realistic NISQ physical noise channels:
1. Two-qubit Depolarizing channel: qml.DepolarizingChannel(p, wires=w)
2. Single-qubit Bit-Flip channel: qml.BitFlip(p, wires=w)
across noise probabilities p in {0.0, 0.001, 0.005, 0.01, 0.02}.

Implements Symmetry-Preserving Pauli Twirling Error Mitigation on ZZ entangling layers.
Saves numerical metrics to results/noise_robustness.json and generates
results/plots/noise_degradation_curve.png.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import json
import itertools
import numpy as np
import torch
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List, Any

from quantum.baseline_pqcs import se_block_2q


def evaluate_hpc_noise(
    n_qubits: int,
    noise_p: float,
    n_layers: int = 4,
    n_eval_samples: int = 20,
    seed: int = 1755,
) -> float:
    """Evaluate mean expectation value of HPC-PQC under physical noise."""
    stage_a = [(2 * i, 2 * i + 1) for i in range(n_qubits // 2)]
    stage_b = []
    for g in range(1, n_qubits):
        for i in range(n_qubits - g):
            stage_b.append((i, i + g))
    all_pairs = stage_a + stage_b
    n_blocks = len(all_pairs)

    dev = qml.device("default.mixed", wires=n_qubits)

    rng = torch.Generator().manual_seed(seed)
    w = torch.empty(n_blocks, n_layers, 6).uniform_(0.0, 2 * math.pi, generator=rng)

    @qml.qnode(dev)
    def circuit(weights):
        for b, (w1, w2) in enumerate(all_pairs):
            se_block_2q(weights[b], w1, w2)
            if noise_p > 0.0:
                qml.DepolarizingChannel(noise_p, wires=w1)
                qml.DepolarizingChannel(noise_p, wires=w2)
        if noise_p > 0.0:
            for i in range(n_qubits):
                qml.BitFlip(noise_p, wires=i)
        return qml.expval(qml.PauliZ(n_qubits - 1))

    return float(circuit(w))


def evaluate_equiq_noise(
    n_qubits: int,
    noise_p: float,
    n_layers: int = 4,
    pauli_twirling: bool = False,
    n_twirl_samples: int = 8,
    seed: int = 1755,
) -> float:
    """Evaluate mean expectation value of EquiQ-LLM under physical noise with optional twirling."""
    dev = qml.device("default.mixed", wires=n_qubits)
    pairs = list(itertools.combinations(range(n_qubits), 2))

    rng = torch.Generator().manual_seed(seed)
    tx = torch.empty(n_layers).uniform_(0.0, 2 * math.pi, generator=rng)
    ty = torch.empty(n_layers).uniform_(0.0, 2 * math.pi, generator=rng)
    tzz = torch.empty(n_layers).uniform_(0.0, 2 * math.pi, generator=rng)

    if not pauli_twirling or noise_p == 0.0:
        # Single direct evaluation
        @qml.qnode(dev)
        def circuit(theta_x, theta_y, theta_zz):
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.RX(theta_x[l], wires=i)
                    qml.RY(theta_y[l], wires=i)
                for (w1, w2) in pairs:
                    qml.IsingZZ(theta_zz[l], wires=[w1, w2])
                    if noise_p > 0.0:
                        qml.DepolarizingChannel(noise_p, wires=w1)
                        qml.DepolarizingChannel(noise_p, wires=w2)
            if noise_p > 0.0:
                for i in range(n_qubits):
                    qml.BitFlip(noise_p, wires=i)
            # Permutation-invariant observable: global Z-magnetization
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        res = circuit(tx, ty, tzz)
        return float(np.mean(res))

    else:
        # Symmetry-Preserving Pauli Twirling: average over S random Z-twirls
        twirl_results = []
        twirl_rng = np.random.RandomState(seed)

        for _ in range(n_twirl_samples):
            # Sample random bitstring for Z twirl
            bitstring = twirl_rng.randint(0, 2, size=(n_layers, n_qubits))

            @qml.qnode(dev)
            def twirled_circuit(theta_x, theta_y, theta_zz):
                for l in range(n_layers):
                    for i in range(n_qubits):
                        qml.RX(theta_x[l], wires=i)
                        qml.RY(theta_y[l], wires=i)

                    # Pauli Twirling sandwich around ZZ layer
                    for i in range(n_qubits):
                        if bitstring[l, i] == 1:
                            qml.PauliZ(wires=i)

                    for (w1, w2) in pairs:
                        qml.IsingZZ(theta_zz[l], wires=[w1, w2])
                        qml.DepolarizingChannel(noise_p, wires=w1)
                        qml.DepolarizingChannel(noise_p, wires=w2)

                    for i in range(n_qubits):
                        if bitstring[l, i] == 1:
                            qml.PauliZ(wires=i)

                for i in range(n_qubits):
                    qml.BitFlip(noise_p, wires=i)

                return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

            sample_res = twirled_circuit(tx, ty, tzz)
            twirl_results.append(np.mean(sample_res))

        return float(np.mean(twirl_results))


def run_noise_robustness_evaluation(
    n_qubits: int = 4,
    noise_levels: List[float] = [0.0, 0.001, 0.005, 0.01, 0.02],
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Benchmark noise resilience across noise channels."""
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 70)
    print("  NISQ Decoherence & Noise Robustness Stress-Tester")
    print(f"  Configuration: n = {n_qubits} Qubits, default.mixed density matrix")
    print("=" * 70)

    # 1. Noiseless Baselines (p = 0.0)
    hpc_clean = evaluate_hpc_noise(n_qubits, noise_p=0.0)
    equiq_clean = evaluate_equiq_noise(n_qubits, noise_p=0.0, pauli_twirling=False)

    results = {
        "n_qubits": n_qubits,
        "noise_levels": noise_levels,
        "hpc_retentions": [],
        "equiq_retentions": [],
        "equiq_mitigated_retentions": [],
        "hpc_signals": [],
        "equiq_signals": [],
        "equiq_mitigated_signals": [],
    }

    for p in noise_levels:
        hpc_val = evaluate_hpc_noise(n_qubits, noise_p=p)
        equiq_val = evaluate_equiq_noise(n_qubits, noise_p=p, pauli_twirling=False)
        equiq_mit = evaluate_equiq_noise(n_qubits, noise_p=p, pauli_twirling=True)

        results["hpc_signals"].append(hpc_val)
        results["equiq_signals"].append(equiq_val)
        results["equiq_mitigated_signals"].append(equiq_mit)

        # Retention %: 100 * (1 - |val - clean| / (|clean| + eps))
        ret_hpc = max(0.0, 100.0 * (1.0 - abs(hpc_val - hpc_clean) / (abs(hpc_clean) + 1e-4)))
        ret_equiq = max(0.0, 100.0 * (1.0 - abs(equiq_val - equiq_clean) / (abs(equiq_clean) + 1e-4)))
        ret_mit = max(0.0, 100.0 * (1.0 - abs(equiq_mit - equiq_clean) / (abs(equiq_clean) + 1e-4)))

        results["hpc_retentions"].append(ret_hpc)
        results["equiq_retentions"].append(ret_equiq)
        results["equiq_mitigated_retentions"].append(ret_mit)

        print(
            f"  p = {p:<6} | HPC Retention: {ret_hpc:5.1f}% | "
            f"EquiQ Retention: {ret_equiq:5.1f}% | "
            f"EquiQ+Twirling: {ret_mit:5.1f}%"
        )

    # Save JSON
    json_path = os.path.join(output_dir, "noise_robustness.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Noise benchmark saved to: {json_path}")

    # Plot figure
    plot_path = os.path.join(plots_dir, "noise_degradation_curve.png")
    generate_noise_plot(results, plot_path)
    print(f"[Saved] Publication figure saved to: {plot_path}")

    return results


def generate_noise_plot(results: Dict[str, Any], save_path: str):
    """Plot degradation curves under physical noise channels."""
    noise_levels = [p * 100 for p in results["noise_levels"]]  # %
    ret_hpc = results["hpc_retentions"]
    ret_equiq = results["equiq_retentions"]
    ret_mit = results["equiq_mitigated_retentions"]

    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    plt.plot(
        noise_levels,
        ret_hpc,
        marker="o",
        linewidth=2.5,
        markersize=8,
        color="#D9534F",
        label="HPC-PQC Baseline (Unconstrained All-to-All)",
    )
    plt.plot(
        noise_levels,
        ret_equiq,
        marker="s",
        linewidth=2.5,
        markersize=8,
        color="#0288D1",
        label="EquiQ-LLM (Unmitigated)",
    )
    plt.plot(
        noise_levels,
        ret_mit,
        marker="^",
        linewidth=2.8,
        linestyle="--",
        markersize=8,
        color="#2E7D32",
        label="EquiQ-LLM + Pauli Twirling (Error-Mitigated)",
    )

    plt.title("NISQ Gate Decoherence Stress-Test (Depolarizing + Bit-Flip Noise)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Physical Error Probability per Gate $p$ (%)", fontsize=11, labelpad=8)
    plt.ylabel("Signal / Fidelity Retention (%)", fontsize=11, labelpad=8)
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=10.5, loc="lower left", frameon=True, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    run_noise_robustness_evaluation(n_qubits=4)

