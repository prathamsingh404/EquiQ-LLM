"""Independent synthetic telemetry evaluation for the seven fixed adapter configurations."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_pipeline.iot_dataset import (
    MultiTierIoTDataset,
    MultiTierIoTEngine,
    load_iot_dataloaders,
)
from models.llm_injector import EquiQModelWrapper
from training.run_benchmarks import BENCHMARK_MODELS
from training.trainer import evaluate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    train, val, test, tokenizer = load_iot_dataloaders(
        dataset_size=120,
        batch_size=4,
        max_length=128,
        tokenizer_name="EleutherAI/gpt-neo-125m",
        seed=1755,
    )
    seen = set().union(
        *(set(loader.dataset.df.prompt) for loader in (train, val, test))
    )
    frame = MultiTierIoTEngine(seed=271828).generate_synthetic_telemetry(1024)
    if set(frame.prompt) & seen or frame.prompt.duplicated().any():
        raise ValueError("Overlapping telemetry prompts")
    data = MultiTierIoTDataset(frame, tokenizer, max_length=128)
    loader = DataLoader(data, batch_size=8, shuffle=False)
    digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    for cfg in BENCHMARK_MODELS:
        name = cfg["name"].lower().replace("-", "_")
        path = args.checkpoints / f"{name}_best.pt"
        torch.manual_seed(1755)
        model = EquiQModelWrapper(adapter_type=cfg["adapter_type"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        if set(state) != {n for n, p in model.named_parameters() if p.requires_grad}:
            raise ValueError(f"Incomplete adapter checkpoint for {name}")
        model.load_state_dict(state, strict=False)
        model.to(device)
        metrics, predictions, targets = evaluate_model(model, loader, device)
        report = dict(
            model=name,
            seed=271828,
            device=str(device),
            torch_version=str(torch.__version__),
            count=len(targets),
            dataset_sha256=digest,
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            metrics=metrics,
            predictions=predictions.tolist(),
            targets=targets.tolist(),
        )
        (args.out / f"{name}.json").write_text(
            json.dumps(report, allow_nan=False, default=float)
        )
        print(name, len(targets), metrics, flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
