# Held-out telemetry results

Each adapter used the same frozen GPT-Neo 125M backbone and two epochs of CPU fine-tuning with seed 1755. The 120 synthetic examples split into 84 training, 18 validation and 18 original test examples. The separate evaluation used seed 271828. None of the 1,024 distinct tokenized prompts matched the original set.

Evaluation ran on an RTX 5050 with Torch 2.14.1+cu130 and Transformers 5.27.1. Training used Transformers 4.57.6. The newer loader reported unexpected legacy attention buffers. The evaluator checked every trainable parameter name, and the analysis checked all seven checkpoint hashes and recomputed errors from predictions.

| Adapter | MAE | R² | MAE minus LoRA | Pointwise 95% interval |
|---|---:|---:|---:|---:|
| classical_lora | 10.2132 | 0.0099 | +0.0000 | [+0.0000, +0.0000] |
| classical_mlp_adapter | 10.2334 | 0.0070 | +0.0202 | [-0.0055, +0.0456] |
| equiq_llm | 10.7991 | -0.1062 | +0.5860 | [+0.3151, +0.8462] |
| qchft_apc | 10.2789 | -0.0048 | +0.0657 | [-0.0170, +0.1462] |
| qchft_aqb | 10.2604 | 0.0012 | +0.0472 | [+0.0267, +0.0681] |
| qchft_hpc | 10.5080 | -0.0446 | +0.2948 | [+0.1508, +0.4390] |
| qchft_mps | 10.2746 | -0.0038 | +0.0615 | [-0.0161, +0.1371] |

Lower MAE is better. Each interval resamples paired prompts 5,000 times with seed 811. These estimates cover one training seed and synthetic data only. They exclude physical quantum measurements and noise sweeps.

Dataset SHA-256 `11368b4ce5dda94a5837992017fb7a77a932ccee28ed7777387b175762f30dbb`. See the [evaluation commands](../README.md#held-out-adapter-comparison).
