import torch
import pytest
from quantum.baseline_pqcs import MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC

@pytest.mark.parametrize("pqc_cls", [MPS_PQC, APC_PQC, HPC_PQC, AQB_PQC])
def test_baseline_pqc_forward(pqc_cls):
    batch_size = 2
    dim = 16
    r = 2
    x = torch.randn(batch_size, dim, requires_grad=True)
    layer = pqc_cls(n_qubits=4, n_layers=2, r=r)
    out = layer(x)
    assert out.shape == (batch_size, r)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
