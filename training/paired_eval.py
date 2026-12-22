"""Paired comparisons of frozen synthetic telemetry predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reports, baseline="classical_lora", resamples=5000):
    """Compare absolute errors in matched order. Intervals are pointwise."""
    if resamples < 1:
        raise ValueError("Expected a positive bootstrap sample count")
    index = {row["model"]: row for row in reports}
    if len(index) != len(reports) or baseline not in index:
        raise ValueError("Duplicate model or missing baseline")
    reference = index[baseline]
    targets = np.asarray(reference["targets"], dtype=float)
    if targets.ndim != 1 or not targets.size or not np.isfinite(targets).all():
        raise ValueError("Invalid targets")
    errors = {}
    for key, report in index.items():
        if any(
            report[k] != reference[k]
            for k in ("dataset_sha256", "seed", "device", "torch_version")
        ):
            raise ValueError("Different evaluation inputs or runtime")
        if report["count"] != len(targets) or not np.array_equal(
            report["targets"], targets
        ):
            raise ValueError("Mismatched targets or order")
        predictions = np.asarray(report["predictions"], dtype=float)
        if predictions.shape != targets.shape or not np.isfinite(predictions).all():
            raise ValueError("Invalid predictions")
        errors[key] = np.abs(predictions - targets)
    result = {}
    for key, values in errors.items():
        delta = values - errors[baseline]
        rng = np.random.default_rng(811)
        means = []
        for start in range(0, resamples, 100):
            ix = rng.integers(
                0, len(targets), size=(min(100, resamples - start), len(targets))
            )
            means.extend(delta[ix].mean(axis=1))
        result[key] = dict(
            n=len(targets),
            mae=float(values.mean()),
            mae_delta=float(delta.mean()),
            pointwise_95=np.quantile(means, [0.025, 0.975]).tolist(),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in sorted(args.directory.glob("*.json"))]
    print(json.dumps(compare(reports), indent=2, allow_nan=False))
