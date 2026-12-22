# EquiQ-LLM: Permutation-Equivariant Quantum Cross-Hybrid Fine-Tuning for Memory-Constrained Edge Foundation Models

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![PennyLane 0.40+](https://img.shields.io/badge/PennyLane-0.40+-gold.svg)](https://pennylane.ai/)
[![Qiskit 1.0+](https://img.shields.io/badge/Qiskit-IBM%20Quantum-6129A1.svg)](https://qiskit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> The local demonstration runs a frozen GPT-Neo model with saved adapters on synthetic IoT telemetry. PennyLane simulates the quantum layers. The hardware tab runs a separate example circuit with Qiskit.

---

## 1. Executive Summary & Problem Formulation

Deploying Large Language Models (LLMs) on edge and fog devices in **Multi-Tier Internet of Things (IoT)** infrastructures (Device $\to$ Edge $\to$ Fog $\to$ Cloud) is severely bounded by memory and energy constraints. Dynamic workloads require predicting the exact **Actual Resource Allocation (%)** (continuous regression in $[0.0, 100.0]$) conditioned on natural-language telemetry describing task arrival rates, wireless SNR, queue delays, battery depletion, and CPU utilization.

### The Baseline: IEEE TQE 2026 (QCHFT)
Our baseline is **"QCHFT: Quantum Cross-Hybrid Fine-Tuning for LLMs"** (*IEEE Transactions on Quantum Engineering*, Vol. 7, May 2026). QCHFT replaces Classical LoRA's linear bottleneck with a Parameterized Quantum Circuit (PQC) using:
- **Automatic Qubit Scaling:** $n = \lceil \log_2(\max(d_{\text{in}}, d_{\text{out}})) \rceil$ via `AmplitudeEmbedding`.
- **Four Topologies:** `MPS-PQC` (1D staircase), `APC-PQC` (brick-wall), `HPC-PQC` (local Stage-A + all-to-all $\binom{n}{2}$ Stage-B contractions), and `AQB-PQC` (angle embedding bottleneck).
- **Rank-Controlled Measurement:** Measures Pauli-$Z$ expectation values on the last $r$ qubits ($r = 2$) and projects back via classical Linear B.

### Three Flaws in Baseline QCHFT:
1. **Quadratic gate and parameter growth in HPC-PQC:** `HPC-PQC` applies unconstrained 2-qubit Strongly Entangling blocks across all $\binom{n}{2}$ wire pairs ($6L$ independent parameters per block). The diagnostic compares sampled gradient variance as the qubit count increases.
2. **Single-Shot Encoding & Unitary Overlap Degeneracy:** Encoding input features only once at circuit initialization limits the learned Fourier expressivity.
3. **Zero Hardware Noise & Symmetry-Breaking Evaluation:** Baseline only evaluated ideal noiseless statevectors, neglecting physical gate decoherence on NISQ processors.

---

## 2. Our Novel Architecture: EquiQ-LLM

EquiQ-LLM resolves these flaws by fusing **Permutation-Equivariant ($S_n$) Quantum Neural Networks** with **Interleaved Data Re-Uploading**:

```text
Frozen LLM Hidden State h in R^{B x S x d_model}
                  │
      ┌───────────┴───────────┐
      │                       │
      ▼                       ▼
Base Frozen Linear         Adapter Side-Branch
W_frozen(h)                   │
(Zero Grads)                  ▼
      │            Down-Projection W_down: d_model -> 2^n
      │                       │
      │                       ▼
      │            State Preparation: AmplitudeEmbedding(x_norm)
      │                       │
      │            ┌──────────┴─────────────────────────┐
      │            │  Layer l in {1..L}:                │
      │            │  1. Re-Uploading: RZ(alpha_l * z_i)│
      │            │  2. Tied Single-Qubit: RX, RY      │
      │            │  3. Tied Entangling: IsingZZ(tzz)  │
      │            └──────────┬─────────────────────────┘
      │                       │
      │                       ▼
      │            Rank-r / Collective Observable Readout:
      │            O = [<Z_i>, <Z_i Z_j>] in R^r
      │                       │
      │                       ▼
      │            Up-Projection W_up: r -> d_model (Linear B)
      │                       │
      └───────────┬───────────┘
                  │
                  ▼ (Residual Sum)
         y = W_frozen(h) + (alpha / r) * W_up( Q_adapter(h) )
```

### Mathematical Theorems:
1. **$S_n$-Permutation Equivariance Theorem:**  
   Every single-qubit rotation is tied across all $n$ wires: $(\theta_{l,x}, \theta_{l,y})$. Every entangling gate is tied across all $\binom{n}{2}$ pairs: $H_{ZZ} = \sum_{i<j} Z_i Z_j$ with shared parameter $\theta_{l,zz}$. The resulting layer unitary commutes with all wire permutations:
   $$[U_l, P_\pi] = 0, \quad \forall \pi \in S_n$$
2. **Dynamical Lie Algebra (DLA) Bounded to $\Theta(n^3)$:**  
   The commutant restriction compresses the DLA dimension from exponential $4^n - 1$ down to:
   $$\dim(\mathfrak{g}_{S_n}) = \binom{n+3}{3} - 1 = \frac{(n+3)(n+2)(n+1)}{6} - 1 = \Theta(n^3)$$
   The dimension bounds the tied generators. The diagnostic measures gradient variance at four circuit sizes.
3. **Interleaved Data Re-Uploading:**  
   Re-injecting scaled feature angles $R_Z(\alpha_l \cdot z_i)$ expands the Fourier bandwidth to $|\omega| \le L(2^n - 1)$.

---

## 3. Directory Structure

```text
EquiQ-LLM/
├── README.md                          # Master documentation & theoretical proofs
├── PROGRESS_AUDIT.md                  # Verification audit logs from each Stop-Think-Verify loop
├── requirements.txt                   # Python dependencies
├── configs/
│   └── default_config.yaml            # IEEE TQE baseline config (SEED=1755, r=2, L=4, LR=5e-4)
├── data_pipeline/
│   ├── iot_dataset.py                 # 4-tier IoT Telemetry Engine & PyTorch DataLoader
│   └── sst2_dataset.py                # Real GLUE SST-2 benchmark loader
├── quantum/
│   ├── encodings.py                   # Automatic Qubit Scaling & Re-Uploading extractors
│   ├── baseline_pqcs.py               # IEEE TQE 2026 baselines: MPS, APC, HPC, AQB
│   ├── equiq_pqc.py                   # Novel S_n-Equivariant Re-Uploading PQC
│   └── qpu_hardware_runner.py         # Real IBM Quantum QPU bridge (SamplerV2 / EstimatorV2)
├── models/
│   ├── classical_baselines.py         # Control 1: Linear LoRA & Control 2: Non-Linear MLP
│   ├── hybrid_adapter.py              # Residual Hybrid Quantum LoRA Layer
│   └── llm_injector.py                # Frozen HuggingFace GPT-Neo/Pythia wrapper & audit
├── diagnostics/
│   ├── barren_plateau_analyzer.py     # Variance scaling Var[dL/dtheta] across n = 4..10
│   └── noise_robustness_eval.py       # NISQ decoherence & Pauli Twirling error mitigation
├── training/
│   ├── trainer.py                     # PyTorch training loop (MSE, MAE, R2, Accuracy)
│   └── run_benchmarks.py              # Master 7-model benchmark runner
├── dashboard/
│   └── app.py                         # Interactive Streamlit Research Workstation
└── tests/
    ├── test_quantum_circuits.py       # Permutation equivariance proof & autograd tests
    └── test_end_to_end.py             # Full LLM + Quantum forward & backward integration test
```

---

## 4. Quickstart & Verification Commands

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

For a Windows presentation using the prepared environment, run from the repository root:

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

On a fresh machine, first run the end-to-end test with internet access to cache GPT-Neo. In the dashboard, run live inference, compare adapters on the leaderboard, then run the example circuit with the IBM token field empty for local sampling.

### 2. Verify Mathematical Permutation Equivariance & Circuit Autograd
```bash
python tests/test_quantum_circuits.py
```
*Numerical proof verified: $[U_{\text{equi}}, P_\pi] = 0$ with commutator norm $< 10^{-5}$ across all permutations $\pi \in S_3$.*

### 3. Verify Frozen LLM + Quantum Autograd Integration
```bash
python tests/test_end_to_end.py
```
*Verifies 100% frozen backbone parameters (125M parameters frozen) and autograd flow into quantum parameters.*

### 4. Run Barren Plateau Prover & Hardware Noise Diagnostics
```bash
python diagnostics/barren_plateau_analyzer.py
python diagnostics/noise_robustness_eval.py
python quantum/qpu_hardware_runner.py
```

### 5. Execute Master 7-Model Benchmark
```bash
python training/run_benchmarks.py
```

### 6. Launch Interactive Streamlit Research Workstation
```bash
streamlit run dashboard/app.py
```

---

## 5. Scientific Results & Parameter Efficiency

The dashboard reads the seven held-out results from [the benchmark CSV](results/benchmark_summary.csv). MAE is measured in allocation percentage points. A negative R² means the model underperformed the test-set mean predictor on squared error.

EquiQ uses **64 trainable quantum parameters** across four injected modules. HPC uses **1,728**, a **27-fold reduction** in this component. Both models also train classical projections and task heads.

---

## Testing the committed circuit stack

Run `python -m pytest -q tests` from a clean checkout before starting the dashboard. All 15 tests passed on the committed source during this check. The simulator and gradient tests do not submit a hardware job or measure device noise.

## Held-out adapter comparison

Use a fresh output directory and a complete set of seven trainable-state checkpoints from the same benchmark configuration. Run from the repository root with the GPT-Neo 125M backbone already cached. The first command evaluates 1,024 synthetic prompts from seed 271828. The second computes paired error differences against Classical-LoRA. It rejects mixed datasets, devices, Torch versions, and inconsistent target order.

```bash
python -m training.heldout --checkpoints checkpoints --out results/heldout --device cuda
python -m training.paired_eval results/heldout
```

Use `--device cpu` for a separate CPU run. A negative difference favors the candidate. Each interval uses 5,000 paired bootstrap resamples over prompts, with seed 811. Intervals are pointwise and do not account for variability across training seeds. The synthetic workload does not establish performance on production telemetry.

On the [1,024-prompt evaluation](docs/heldout-results.md), Classical-LoRA had the lowest mean absolute error (10.2132). EquiQ-LLM scored 10.7991. Its paired error increase was 0.5860, with a pointwise 95% interval of 0.3151 to 0.8462. All seven models explained little or none of the target variance.
