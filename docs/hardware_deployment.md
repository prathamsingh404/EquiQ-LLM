# IBM Quantum hardware bridge

From the project root, run `python -m quantum.qpu_hardware_runner` with `IBM_QUANTUM_TOKEN` unset to sample the six-qubit example circuit locally. The runner writes OpenQASM 3 to `results/equiq_circuit.qasm` and prints depth, basis-gate counts and sampled Pauli-Z expectations.

For physical execution, set the token in your environment or enter it in the dashboard. The bridge selects an accessible operational backend, transpiles to its target and submits 1,024 shots through SamplerV2. The separate basis-gate inspector reports a generic decomposition. The hardware bridge runs an example circuit with fixed parameters.
