import os
from qiskit import qasm3

def test_qasm_validity():
    qasm_file = "results/equiq_circuit.qasm"
    assert os.path.exists(qasm_file), "QASM file missing!"
    qc = qasm3.load(qasm_file)
    assert qc.num_qubits == 6
    assert qc.depth() > 0

def test_hardware_submission_uses_backend_basis(monkeypatch):
    from qiskit.primitives import StatevectorSampler
    from qiskit.providers.fake_provider import GenericBackendV2
    import qiskit_ibm_runtime as runtime
    from quantum.qpu_hardware_runner import build_qiskit_equiq_circuit, execute_circuit

    backend = GenericBackendV2(3, basis_gates=["cx", "rz", "sx", "x"])
    class Service:
        def __init__(self, channel, token):
            assert channel == "ibm_quantum_platform"

        def least_busy(self, **filters):
            assert filters["min_num_qubits"] == 3
            return backend

    class Sampler:
        def __init__(self, mode):
            assert mode is backend

        def run(self, circuits, shots):
            assert set(circuits[0].count_ops()) <= set(backend.operation_names)
            return StatevectorSampler(seed=1755).run(circuits, shots=shots)

    monkeypatch.setattr(runtime, "QiskitRuntimeService", Service)
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    circuit = build_qiskit_equiq_circuit(n_qubits=3, n_layers=1)
    result = execute_circuit(circuit, token="test", shots=32)
    assert sum(result["counts"].values()) == 32
    assert len(result["pauli_z_expvals"]) == 3
