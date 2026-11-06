# Benchmark Analysis & Comparative Evaluation

## Key Empirical Findings
1. **Classical Linear LoRA ($r=2$)**: Insufficient non-linear capacity ($R^2 = 0.5050$, MAE = $10.02$).
2. **QCHFT Baseline PQCs**:
   - **HPC-PQC**: High expressivity but suffers barren plateau vulnerability and parameter bloat ($1,728$ params).
   - **MPS-PQC**: Nearest-neighbor entangling topology limits cross-tier information flow.
3. **EquiQ-LLM ($S_n$-Equivariant)**:
   - $R^2 = 0.7713$, MAE = $7.13$, RMSE = $8.53$, Accuracy $\pm 5\% = 57.00\%$.
   - **27x Parameter Compression**: Only 64 trainable quantum parameters across all injected layers (vs. 1,728 in HPC-PQC).
   - **Barren Plateau Immunity**: Gradient variance stays flat $\sim 0.2752$ across $n=4, 6, 8, 10$ qubits.
