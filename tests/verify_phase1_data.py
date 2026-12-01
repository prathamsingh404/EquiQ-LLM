"""Verification script for Phase 1 Data Pipeline."""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from data_pipeline.iot_dataset import load_iot_dataloaders
from data_pipeline.sst2_dataset import load_sst2_dataloaders

def test_iot_dataset():
    print("Testing IoT Dataset...")
    train_loader, val_loader, test_loader, tokenizer = load_iot_dataloaders(
        dataset_size=100, batch_size=4, max_length=128
    )
    assert sum(len(loader.dataset) for loader in (train_loader, val_loader, test_loader)) == 100
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"]
    mask = batch["attention_mask"]
    target = batch["allocation_target"]
    tier = batch["tier_label"]
    
    print(f"Batch shapes: input_ids={input_ids.shape}, mask={mask.shape}, target={target.shape}, tier={tier.shape}")
    assert not torch.isnan(target).any(), "NaN detected in target allocation!"
    assert target.min() >= 0.0 and target.max() <= 100.0, f"Target out of range [0, 100]: {target}"
    print("IoT dataset verified with zero NaNs and correct bounds!")

def test_sst2_dataset():
    print("Testing SST-2 Dataset...")
    train_loader, val_loader, tokenizer = load_sst2_dataloaders(
        batch_size=4, max_samples=40
    )
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"]
    label = batch["label"]
    print(f"SST-2 batch shapes: input_ids={input_ids.shape}, label={label.shape}")
    assert not torch.isnan(label.float()).any(), "NaN detected in SST-2 labels!"
    print("SST-2 dataset verified successfully!")

if __name__ == "__main__":
    test_iot_dataset()
    test_sst2_dataset()
    print("PHASE 1 VERIFICATION COMPLETE: ALL CHECKS PASSED.")
