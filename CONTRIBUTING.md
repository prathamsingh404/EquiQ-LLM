# Contributing to EquiQ-LLM

We welcome contributions to quantum fine-tuning architectures, novel equivariant ansatzes, and edge foundation model optimizations.

## Development Workflow
1. Fork the repository and create your branch from `main`.
2. Install dependencies: `pip install -r requirements.txt`.
3. Ensure zero mocked simulations: all quantum circuits must execute real PennyLane QNodes or Qiskit circuits.
4. Run the test suite: `python -m pytest tests/`.
5. Submit a detailed Pull Request.
