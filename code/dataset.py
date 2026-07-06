#!/usr/bin/env python
"""
DNA Streaming Dataset Module.
Handles low-memory streaming from sequences.csv and filtered_variants.csv,
and implements biology-inspired Data Augmentation (Random Reverse Complement).
"""
import csv
import math
import random
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import IterableDataset

# Nucleotide one-hot mapping
NUC_MAP = {
    'A': 0, 'a': 0,
    'C': 1, 'c': 1,
    'G': 2, 'g': 2,
    'T': 3, 't': 3
}

def one_hot_encode(seq: str) -> torch.Tensor:
    """One-hot encode DNA sequence string into (4, L) float tensor."""
    encoded = np.zeros((4, len(seq)), dtype=np.float32)
    for i, char in enumerate(seq):
        idx = NUC_MAP.get(char)
        if idx is not None:
            encoded[idx, i] = 1.0
    return torch.from_numpy(encoded)

def reverse_complement(seq: str) -> str:
    """Fast reverse complement of a DNA sequence string."""
    rc_map = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
    return seq.translate(rc_map)[::-1]

def parse_maf(attributes: str) -> float:
    """Parse Global Minor Allele Frequency (MAF) from GVF attributes."""
    for item in attributes.split(';'):
        if '=' in item:
            key, val = item.split('=', 1)
            if key == 'global_minor_allele_frequency':
                try:
                    # Format: "1|0.104199|531"
                    return float(val.split('|')[1])
                except (IndexError, ValueError):
                    pass
            elif key in ('AFR', 'EUR', 'AMR', 'EAS', 'SAS'):
                try:
                    return float(val)
                except ValueError:
                    pass
    return 0.0

class DNAStreamingDataset(IterableDataset):
    """
    Streaming dataset that reads sequences.csv and filtered_variants.csv line-by-line.
    Supports random reverse complement augmentation for training.
    """
    def __init__(self, sequences_path: Path, variants_path: Path, 
                 mode: str = "train", max_samples: int = -1, use_augmentation: bool = True):
        super().__init__()
        self.sequences_path = sequences_path
        self.variants_path = variants_path
        self.mode = mode
        self.max_samples = max_samples
        self.use_augmentation = use_augmentation and (mode == "train")

    def __iter__(self):
        seq_file = open(self.sequences_path, 'r', newline='')
        var_file = open(self.variants_path, 'r', newline='')
        
        seq_reader = csv.reader(seq_file)
        var_reader = csv.reader(var_file)
        
        # Skip headers
        next(seq_reader)
        next(var_reader)
        
        global_idx = 0
        count = 0
        try:
            for seq_row, var_row in zip(seq_reader, var_reader):
                chrom = seq_row[0]
                pos = seq_row[1]
                
                # Check train/val split using modulo of total rows read
                is_val = (global_idx % 10 == 0)
                global_idx += 1
                
                if (self.mode == "val" and not is_val) or (self.mode == "train" and is_val):
                    continue
                
                # Parse target MAF and log-transform it to stabilize training
                maf = parse_maf(var_row[6])
                # Down-sample zero MAF variants to balance both training and validation datasets
                if maf == 0.0 and random.random() > 0.15:
                    continue
                
                ref_seq = seq_row[3]
                alt_seq = seq_row[4]
                if not ref_seq or not alt_seq:
                    continue
                
                # DNA Data Augmentation: Random Reverse Complement (50% probability)
                if self.use_augmentation and random.random() < 0.5:
                    ref_seq = reverse_complement(ref_seq)
                    alt_seq = reverse_complement(alt_seq)
                
                # One-hot encode and concatenate Ref and Alt sequences (8 channels)
                x_ref = one_hot_encode(ref_seq)
                x_alt = one_hot_encode(alt_seq)
                x = torch.cat([x_ref, x_alt], dim=0)
                
                y = torch.tensor([maf], dtype=torch.float32)
                
                yield x, y
                
                count += 1
                if self.max_samples > 0 and count >= self.max_samples:
                    break
        finally:
            seq_file.close()
            var_file.close()
