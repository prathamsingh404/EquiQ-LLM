"""Quantum modules package for EquiQ-LLM."""
from .encodings import (
    compute_qubit_count,
    prepare_amplitude_features,
    extract_reuploading_features,
)
from .baseline_pqcs import (
    MPS_PQC,
    APC_PQC,
    HPC_PQC,
    AQB_PQC,
    se_block_2q,
)
from .equiq_pqc import EquiQ_PQC

__all__ = [
    "compute_qubit_count",
    "prepare_amplitude_features",
    "extract_reuploading_features",
    "MPS_PQC",
    "APC_PQC",
    "HPC_PQC",
    "AQB_PQC",
    "se_block_2q",
    "EquiQ_PQC",
]

