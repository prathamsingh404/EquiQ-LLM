"""GLUE SST-2 Benchmark Dataset Loader for NLP Classification Verification.

Loads the real Stanford Sentiment Treebank (SST-2) benchmark via HuggingFace
`datasets` with local caching for offline use.
"""

from __future__ import annotations
import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, Any, Optional
import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerBase


class SST2Dataset(Dataset):
    """PyTorch Dataset wrapper for SST-2."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 64,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        prompt = f"Sentence: {text} | Sentiment classification (positive or negative):"

        encoded = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def load_sst2_dataloaders(
    batch_size: int = 4,
    tokenizer_name: str = "EleutherAI/pythia-160m",
    max_length: int = 64,
    max_samples: int = 500,
    seed: int = 1755,
) -> Tuple[DataLoader, DataLoader, PreTrainedTokenizerBase]:
    """Load SST-2 dataset through HuggingFace datasets and its local cache."""
    from datasets import load_dataset

    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    raw_dataset = load_dataset(
        "nyu-mll/glue", "sst2", revision="bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    )
    train = raw_dataset["train"][:max_samples]
    validation = raw_dataset["validation"][:max(1, max_samples // 4)]
    train_texts, train_labels = train["sentence"], train["label"]
    val_texts, val_labels = validation["sentence"], validation["label"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SST2Dataset(train_texts, train_labels, tokenizer, max_length=max_length)
    val_ds = SST2Dataset(val_texts, val_labels, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, tokenizer

