import torch
import pytest
from quantum.baseline_pqcs import MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC

@pytest.mark.parametrize("pqc_cls", [MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC])
def test_baseline_pqc_forward(pqc_cls):
    batch_size = 2
    dim = 16
    r = 2
    x = torch.randn(batch_size, dim, requires_grad=True)
    kwargs = {"d_in": dim} if pqc_cls is AQB_PQC else {}
    layer = pqc_cls(n_qubits=4, n_layers=2, r=r, **kwargs)
    out = layer(x)
    assert out.shape == (batch_size, r)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None

    noisy = pqc_cls(n_qubits=4, n_layers=2, r=r, noise_p=0.01, **kwargs)
    noisy.load_state_dict(layer.state_dict())
    with torch.no_grad():
        measured = noisy(x)
    assert measured.shape == out.shape
    assert torch.isfinite(measured).all()
    assert not torch.allclose(measured, out)
