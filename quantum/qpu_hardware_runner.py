"""Real IBM Quantum QPU Hardware Bridge & Transpilation Inspector.

Connects EquiQ-LLM to IBM Quantum Hardware using qiskit-ibm-runtime (SamplerV2 / EstimatorV2).
If IBM_QUANTUM_TOKEN is set, dispatches forward-pass inference to an actual
superconducting quantum processor (e.g. ibm_brisbane, ibm_sherbrooke).
Otherwise, performs exact local StatevectorSampler execution, transpiles to
Eagle/Heron native basis gates (ECR, CZ, SX, RZ), analyzes circuit depth and CNOT count,
and exports standard OpenQASM 3.0 code.
"""

from __future__ import annotations
import os
import math
import itertools
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch

import qiskit
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
import qiskit.qasm3


def build_qiskit_equiq_circuit(
    n_qubits: int = 6,
    n_layers: int = 4,
    theta_x: Optional[List[float]] = None,
    theta_y: Optional[List[float]] = None,
    theta_zz: Optional[List[float]] = None,
    alpha: Optional[List[float]] = None,
    z_features: Optional[List[float]] = None,
    measure: bool = True,
) -> QuantumCircuit:
    """Construct the exact EquiQ-LLM circuit in Qiskit."""
    qc = QuantumCircuit(n_qubits, n_qubits if measure else 0)

    # Defaults if not provided
    if theta_x is None:
        theta_x = [0.785] * n_layers
    if theta_y is None:
        theta_y = [0.523] * n_layers
    if theta_zz is None:
        theta_zz = [0.392] * n_layers
    if alpha is None:
        alpha = [1.0] * n_layers
    if z_features is None:
        z_features = [0.5] * n_qubits

    pairs = list(itertools.combinations(range(n_qubits), 2))

    for l in range(n_layers):
        # 1. Interleaved Data Re-Uploading Block
        scale = alpha[l]
        for i in range(n_qubits):
            qc.rz(scale * z_features[i], i)

        # 2. S_n-Equivariant Single-Qubit Rotations (Tied Parameters)
        tx = theta_x[l]
        ty = theta_y[l]
        for i in range(n_qubits):
            qc.rx(tx, i)
            qc.ry(ty, i)

        # 3. S_n-Equivariant All-to-All ZZ Entangling Layer (Tied Interaction)
        tzz = theta_zz[l]
        for (w1, w2) in pairs:
            qc.rzz(tzz, w1, w2)

    if measure:
        qc.measure(range(n_qubits), range(n_qubits))

    return qc


def transpile_and_analyze(
    qc: QuantumCircuit,
    optimization_level: int = 2,
) -> Dict[str, Any]:
    """Analyze quantum circuit metrics and export OpenQASM 3.0."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    # Transpile targeting IBM Heron / Eagle basis gate set
    basis_gates = ["cz", "sx", "x", "rz", "id"]
    try:
        from qiskit.providers.fake_provider import GenericBackendV2
        fake_backend = GenericBackendV2(num_qubits=max(127, qc.num_qubits), basis_gates=basis_gates)
        pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=fake_backend)
        transpiled = pm.run(qc)
    except Exception:
        # Fallback to standard transpiler
        transpiled = qiskit.transpile(
            qc,
            basis_gates=basis_gates,
            optimization_level=optimization_level,
        )

    # Count gates
    gate_counts = dict(transpiled.count_ops())
    total_gates = sum(gate_counts.values())
    two_qubit_gates = gate_counts.get("cz", 0) + gate_counts.get("cx", 0) + gate_counts.get("ecr", 0)
    circuit_depth = transpiled.depth()

    # Generate OpenQASM 3.0 string
    qasm3_str = qiskit.qasm3.dumps(qc)

    return {
        "num_qubits": qc.num_qubits,
        "circuit_depth": circuit_depth,
        "total_gates": total_gates,
        "two_qubit_gates": two_qubit_gates,
        "gate_breakdown": gate_counts,
        "transpiled_circuit": transpiled,
        "qasm3": qasm3_str,
    }


def execute_circuit(
    qc: QuantumCircuit,
    token: Optional[str] = None,
    backend_name: Optional[str] = None,
    shots: int = 1024,
) -> Dict[str, Any]:
    """Execute EquiQ-LLM circuit on real IBM QPU (if token provided) or local exact StatevectorSampler."""
    ibm_token = token or os.environ.get("IBM_QUANTUM_TOKEN")

    if ibm_token:
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
            print(f"Connecting to IBM Quantum Runtime with authenticated token...")
            service = QiskitRuntimeService(channel="ibm_quantum", token=ibm_token)

            if backend_name:
                backend = service.backend(backend_name)
            else:
                backend = service.least_busy(operational=True, simulator=False)

            print(f"Dispatched to real IBM QPU hardware: {backend.name}")
            sampler = SamplerV2(backend)
            job = sampler.run([(qc,)], shots=shots)
            job_id = job.job_id()
            print(f"Hardware Job ID: {job_id}. Awaiting QPU execution...")
            result = job.result()
            counts = result[0].data.meas.get_counts()
            return {
                "target": f"Real IBM QPU ({backend.name})",
                "job_id": job_id,
                "counts": counts,
                "shots": shots,
            }
        except Exception as e:
            print(f"[Warning] IBM QPU submission failed ({e}), falling back to local exact sampler.")

    # Local exact simulation
    sampler = StatevectorSampler()
    job = sampler.run([(qc,)], shots=shots)
    result = job.result()
    pub_result = result[0]
    # In Qiskit 2.x, extract bitstring counts from BitArray
    bit_array = pub_result.data.c
    counts = bit_array.get_counts()

    # Compute Pauli-Z expectation values from counts
    n_qubits = qc.num_qubits
    expvals = []
    for i in range(n_qubits):
        # Qiskit bitstrings are ordered from wire (n-1) down to 0
        p0 = sum(cnt for bitstr, cnt in counts.items() if bitstr[n_qubits - 1 - i] == "0") / shots
        p1 = 1.0 - p0
        expvals.append(p0 - p1)

    return {
        "target": "Local Qiskit StatevectorSampler (Exact Physical Simulation)",
        "job_id": "local_exact_001",
        "counts": counts,
        "shots": shots,
        "pauli_z_expvals": expvals,
    }


def run_hardware_bridge_inspection(
    n_qubits: int = 6,
    n_layers: int = 4,
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Execute complete hardware transpilation and inference inspection."""
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  IBM Quantum Hardware Bridge: Transpilation & Execution Inspector")
    print("=" * 70)

    qc = build_qiskit_equiq_circuit(n_qubits=n_qubits, n_layers=n_layers, measure=True)
    metrics = transpile_and_analyze(qc)

    print(f"  Qubit Count:             {metrics['num_qubits']}")
    print(f"  Transpiled Depth:        {metrics['circuit_depth']}")
    print(f"  Total Native Gates:      {metrics['total_gates']}")
    print(f"  Total 2-Qubit (CZ) Gates: {metrics['two_qubit_gates']}")
    print(f"  Gate Breakdown:          {metrics['gate_breakdown']}")

    # Save OpenQASM 3.0 file
    qasm_file = os.path.join(output_dir, "equiq_circuit.qasm")
    with open(qasm_file, "w") as f:
        f.write(metrics["qasm3"])
    print(f"  Exported OpenQASM 3.0:   {qasm_file}")

    # Run execution
    exec_res = execute_circuit(qc, shots=1024)
    print(f"\n  Execution Target:        {exec_res['target']}")
    if "pauli_z_expvals" in exec_res:
        print(f"  Pauli-Z Expectation Values: {[round(v, 4) for v in exec_res['pauli_z_expvals']]}")

    metrics["execution"] = {
        "target": exec_res["target"],
        "job_id": exec_res["job_id"],
        "shots": exec_res["shots"],
        "sample_counts": dict(list(exec_res["counts"].items())[:5]),
    }

    return metrics


if __name__ == "__main__":
    run_hardware_bridge_inspection(n_qubits=6, n_layers=4)

