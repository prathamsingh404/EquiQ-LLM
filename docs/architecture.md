# EquiQ-LLM System Architecture & Module Breakdown

## End-to-End Information Flow

```
Input Telemetry Text --> HuggingFace LLM Backbone (100% Frozen Weights)
                                 |
           +---------------------+---------------------+
           |                                           |
   Frozen q_proj / v_proj                      Residual Adapter Branch
           |                                           |
           |                                   Linear Down-Projection
           |                                           |
           |                                    Quantum Circuit
           |                                (EquiQ-LLM / Baseline PQC)
           |                                           |
           |                                    Linear Up-Projection
           |                                           |
           +---------------------+---------------------+
                                 |
                           Summation: y = W_frozen(h) + alpha * W_up(Q(h))
                                 |
                        Downstream Task Head (Regression Head: [0, 100]%)
```
