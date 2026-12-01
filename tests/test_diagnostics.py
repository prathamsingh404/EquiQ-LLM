from diagnostics.barren_plateau_analyzer import run_barren_plateau_analysis
from diagnostics.noise_robustness_eval import run_noise_robustness_evaluation


def test_barren_plateau_quick(tmp_path):
    result = run_barren_plateau_analysis([3], n_samples=3, n_layers=2, output_dir=str(tmp_path))
    for key in ("equiq_variances", "hpc_variances"):
        assert result[key][0] > 0
    assert (tmp_path / "plots/barren_plateau_scaling.png").is_file()


def test_noise_eval_quick(tmp_path):
    result = run_noise_robustness_evaluation(3, [0.0, 0.01], str(tmp_path))
    for key in ("hpc_retentions", "equiq_retentions"):
        assert abs(result[key][0] - 100) < 0.01
        assert 0 < result[key][1] < 100
    assert (tmp_path / "plots/noise_degradation_curve.png").is_file()
