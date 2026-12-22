import pytest
from training.paired_eval import compare


def rows():
    base = dict(
        model="classical_lora",
        device="cpu",
        torch_version="fixture",
        count=3,
        dataset_sha256="same",
        seed=271828,
        predictions=[0, 1, 2],
        targets=[2, 3, 4],
    )
    return [base, dict(base, model="other", predictions=[1, 2, 3])]


def test_constant_paired_difference_and_order():
    a, b = rows()
    result = compare([a, b], resamples=101)
    assert result == compare([b, a], resamples=101)
    assert result["other"]["pointwise_95"] == [-1, -1]
    assert result["classical_lora"]["mae_delta"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("targets", [4, 3, 2]),
        ("dataset_sha256", "different"),
        ("predictions", [0, float("nan"), 0]),
        ("predictions", [1]),
        ("count", 2),
        ("device", "cuda"),
        ("model", "classical_lora"),
    ],
)
def test_rejects_unpaired_evidence(field, value):
    a, b = rows()
    b[field] = value
    with pytest.raises(ValueError):
        compare([a, b], resamples=5)
