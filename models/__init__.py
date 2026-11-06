"""Models package for EquiQ-LLM."""
from .classical_baselines import ClassicalLoRAAdapter, ClassicalMLPAdapter
from .hybrid_adapter import HybridQuantumLoRALayer
from .llm_injector import EquiQModelWrapper, inject_adapters_into_llm

__all__ = [
    "ClassicalLoRAAdapter",
    "ClassicalMLPAdapter",
    "HybridQuantumLoRALayer",
    "EquiQModelWrapper",
    "inject_adapters_into_llm",
]

