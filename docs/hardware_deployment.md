# IBM Quantum QPU Hardware Deployment Guide

## Hardware Specifications
- **Target Backend**: IBM Quantum Eagle / Heron 127-qubit / 156-qubit QPUs (e.g. `ibm_brisbane`, `ibm_sherbrooke`, `ibm_kyiv`).
- **Native Basis Gates**: `cz`, `sx`, `x`, `rz`, `id`.
- **API Runtime**: `qiskit-ibm-runtime>=0.20.0` using `SamplerV2` and `EstimatorV2`.

## Execution Commands
```bash
# 1. Local statevector verification
python -m quantum.qpu_hardware_runner --token test_token --backend ibm_brisbane

# 2. OpenQASM export verification
cat results/equiq_circuit.qasm
```
