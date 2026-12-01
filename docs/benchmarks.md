# Benchmark results

The presentation run uses 80 generated telemetry states, split into 56 training, 12 validation and 12 test examples with seed 1755. Each adapter trains for two epochs. The validation set selects the checkpoint for the final test.

The [benchmark summary](../results/benchmark_summary.csv) contains test MAE, RMSE, R², tolerance accuracy, parameter counts and timings for each of the seven adapters. The dashboard reads this file directly. MAE and RMSE use allocation percentage points. Tolerance accuracy counts predictions within five points of the synthetic target.

EquiQ uses 64 quantum parameters across four modules, compared with 1,728 for HPC. Compare predictive performance separately using the held-out metrics. The [gradient experiment](../results/barren_plateau_variance.json) records the sampled gradients at each qubit count.

Noise retention in the leaderboard compares clean and noisy test MAE for the same trained weights. Classical rows use 100% because they have no quantum gates. The separate [noise diagnostic](../results/noise_robustness.json) measures circuit observables on representative circuits.
