import pytest
from diagnostics.barren_plateau_analyzer import compute_gradient_variance
from diagnostics.noise_robustness_eval import evaluate_under_noise

def test_barren_plateau_quick():
    var_equiq = compute_gradient_variance(n_qubits=4, n_layers=2, n_samples=3, is_equiq=True)
    assert var_equiq >= 0.0

def test_noise_eval_quick():
    mse_clean = evaluate_under_noise(noise_prob=0.0, noise_type="depolarizing")
    assert mse_clean >= 0.0
