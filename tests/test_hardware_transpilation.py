import os
from qiskit import QuantumCircuit

def test_qasm_validity():
    qasm_file = "results/equiq_circuit.qasm"
    assert os.path.exists(qasm_file), "QASM file missing!"
    qc = QuantumCircuit.from_qasm_file(qasm_file)
    assert qc.num_qubits == 6
    assert qc.depth() > 0
