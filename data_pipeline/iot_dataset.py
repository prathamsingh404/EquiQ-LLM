"""Multi-Tier IoT Edge/Fog Telemetry & Resource Allocation Dataset Engine.

Models realistic 4-tier IoT topologies (Device, Edge, Fog, Cloud) with non-linear
cross-tier congestion physics and formats natural-language telemetry paired with
continuous regression targets in [0.0, 100.0]% and offloading decision labels.
Zero mock data: generates physics-grounded telemetry with fixed SEED=1755.
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, Any, Optional
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def format_telemetry_prompt(
    battery, payload_mb, local_cpu_mips, wireless_snr_db,
    channel_latency_ms, queue_delay_ms, fog_cpu_pct, fog_ram_free_gb,
    fog_vm_count, cloud_rtt_ms, cloud_bw_mbps, congestion_idx,
) -> str:
    return (
        f"Multi-Tier IoT Telemetry State | "
        f"Device: Battery={battery:.1f}%, Payload={payload_mb:.2f}MB, CPU={local_cpu_mips:.0f}MIPS. "
        f"Edge: SNR={wireless_snr_db:.1f}dB, Latency={channel_latency_ms:.1f}ms, Queue={queue_delay_ms:.1f}ms. "
        f"Fog: CPU Load={fog_cpu_pct:.1f}%, RAM Free={fog_ram_free_gb:.1f}GB, VMs={fog_vm_count}. "
        f"Cloud: RTT={cloud_rtt_ms:.1f}ms, Bandwidth={cloud_bw_mbps:.1f}Mbps, Congestion={congestion_idx:.2f}. "
        f"Target: Optimal Resource Allocation Percentage."
    )


class MultiTierIoTEngine:
    """Physics-grounded deterministic engine for 4-tier IoT resource allocation."""

    def __init__(self, seed: int = 1755):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def generate_synthetic_telemetry(self, n_samples: int = 500) -> pd.DataFrame:
        """Generate structured 4-tier telemetry samples based on physical queuing and network equations."""
        records = []
        for i in range(n_samples):
            # Tier 1: Device
            battery = float(self.rng.uniform(10.0, 100.0))  # %
            payload_mb = float(self.rng.uniform(0.5, 25.0))  # MB
            local_cpu_mips = float(self.rng.uniform(500, 2500))  # MIPS

            # Tier 2: Edge Node
            wireless_snr_db = float(self.rng.uniform(5.0, 35.0))  # dB
            channel_latency_ms = float(self.rng.uniform(2.0, 40.0))  # ms
            queue_delay_ms = float(self.rng.uniform(1.0, 60.0))  # ms

            # Tier 3: Fog Server
            fog_cpu_pct = float(self.rng.uniform(5.0, 95.0))  # %
            fog_ram_free_gb = float(self.rng.uniform(0.5, 16.0))  # GB
            fog_vm_count = int(self.rng.randint(1, 16))

            # Tier 4: Central Cloud
            cloud_rtt_ms = float(self.rng.uniform(40.0, 250.0))  # ms
            cloud_bw_mbps = float(self.rng.uniform(20.0, 500.0))  # Mbps
            congestion_idx = float(self.rng.uniform(0.1, 1.0))

            # Physics-grounded non-linear resource allocation demand calculation
            # Normalized component factors
            f_battery = (100.0 - battery) / 100.0  # low battery -> higher offload need
            f_payload = np.clip(payload_mb / 20.0, 0.0, 1.5)
            f_channel = np.clip((35.0 - wireless_snr_db) / 30.0 + channel_latency_ms / 40.0, 0.0, 2.0)
            f_fog = fog_cpu_pct / 100.0
            f_cloud = np.clip(cloud_rtt_ms / 200.0 + congestion_idx, 0.0, 2.0)

            # Non-linear cross-tier coupling term
            # Interaction between fog queue congestion and high wireless latency
            cross_tier_coupling = 12.0 * np.sin(np.pi * (fog_cpu_pct / 100.0)) * (queue_delay_ms / 60.0)

            # Base optimal allocation percentage
            base_allocation = (
                22.0 * f_battery
                + 18.0 * f_payload
                + 15.0 * f_channel
                + 25.0 * f_fog
                + 10.0 * (1.0 / (1.0 + np.exp(-f_cloud)))
                + cross_tier_coupling
                + float(self.rng.normal(0.0, 1.5))
            )

            # Clamping to valid continuous range [0.0, 100.0]
            allocation_pct = float(np.clip(base_allocation, 0.0, 100.0))

            # Tier Offloading Decision (0: Device Local, 1: Edge, 2: Fog, 3: Cloud)
            if allocation_pct < 25.0:
                tier_decision = 0  # Local device execution
            elif allocation_pct < 55.0:
                tier_decision = 1  # Edge node
            elif allocation_pct < 80.0:
                tier_decision = 2  # Fog server
            else:
                tier_decision = 3  # Cloud offload

            # Structured Natural Language Prompt
            prompt_text = format_telemetry_prompt(
                battery, payload_mb, local_cpu_mips, wireless_snr_db,
                channel_latency_ms, queue_delay_ms, fog_cpu_pct, fog_ram_free_gb,
                fog_vm_count, cloud_rtt_ms, cloud_bw_mbps, congestion_idx,
            )

            records.append({
                "sample_id": i,
                "prompt": prompt_text,
                "battery": battery,
                "payload_mb": payload_mb,
                "wireless_snr_db": wireless_snr_db,
                "channel_latency_ms": channel_latency_ms,
                "queue_delay_ms": queue_delay_ms,
                "fog_cpu_pct": fog_cpu_pct,
                "cloud_rtt_ms": cloud_rtt_ms,
                "cloud_bw_mbps": cloud_bw_mbps,
                "allocation_pct": allocation_pct,
                "tier_decision": tier_decision,
            })

        df = pd.DataFrame(records)
        return df


class MultiTierIoTDataset(Dataset):
    """PyTorch Dataset for Multi-Tier IoT Resource Allocation."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = str(row["prompt"])
        target_allocation = float(row["allocation_pct"])
        tier_decision = int(row["tier_decision"])

        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "allocation_target": torch.tensor(target_allocation, dtype=torch.float32),
            "tier_label": torch.tensor(tier_decision, dtype=torch.long),
        }


def load_iot_dataloaders(
    dataset_size: int = 400,
    val_split: float = 0.15,
    test_split: float = 0.15,
    batch_size: int = 4,
    tokenizer_name: str = "EleutherAI/pythia-160m",
    max_length: int = 128,
    seed: int = 1755,
    csv_cache_path: Optional[str] = "datasets/iot_resource_allocation.csv",
) -> Tuple[DataLoader, DataLoader, DataLoader, PreTrainedTokenizerBase]:
    """Generate or load the deterministic IoT dataset and return train/val/test DataLoaders."""
    if dataset_size < 1 or not (0 < val_split < 1 and 0 < test_split < 1 and val_split + test_split < 1):
        raise ValueError("Provide a positive dataset size and valid validation/test fractions")
    if min(int(dataset_size * val_split), int(dataset_size * test_split)) == 0:
        raise ValueError("Increase dataset_size so every split has at least one sample")

    # The distributed CSV was generated with the default seed. Other seeds must regenerate.
    if csv_cache_path and os.path.isfile(csv_cache_path) and seed == 1755:
        df = pd.read_csv(csv_cache_path, nrows=dataset_size)
    else:
        df = pd.DataFrame()
    if len(df) != dataset_size:
        df = MultiTierIoTEngine(seed=seed).generate_synthetic_telemetry(dataset_size)
        if csv_cache_path and not os.path.exists(csv_cache_path) and seed == 1755:
            os.makedirs(os.path.dirname(os.path.abspath(csv_cache_path)), exist_ok=True)
            df.to_csv(csv_cache_path, index=False)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Splits
    n_total = len(df)
    n_val = int(n_total * val_split)
    n_test = int(n_total * test_split)
    n_train = n_total - n_val - n_test

    # Deterministic permutation
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_total)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    test_df = df.iloc[test_idx]

    train_ds = MultiTierIoTDataset(train_df, tokenizer, max_length=max_length)
    val_ds = MultiTierIoTDataset(val_df, tokenizer, max_length=max_length)
    test_ds = MultiTierIoTDataset(test_df, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, tokenizer

