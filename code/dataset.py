#!/usr/bin/env python
"""
DNA Streaming Dataset Module.
Handles low-memory streaming from processed/dataset.parquet (or sequences.csv/filtered_variants.csv),
implements biologically robust chromosome-based data splitting with instant row-group skipping,
and biology-inspired Data Augmentation (Random Reverse Complement).
"""
import csv
import math
import random
import zlib
import numpy as np
from pathlib import Path
from typing import List, Optional, Set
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

DEFAULT_VAL_CHROMS = {'7', 'chr7'}

class DNAStreamingDataset(IterableDataset):
    """
    Streaming dataset reading from processed/dataset.parquet (or sequences.csv/filtered_variants.csv).
    Supports chromosome-based train/val split with parquet row-group filtering to prevent genomic context leakage.
    """
    def __init__(
        self, 
        parquet_path: Optional[Path] = None, 
        sequences_path: Optional[Path] = None, 
        variants_path: Optional[Path] = None, 
        mode: str = "train", 
        max_samples: int = -1, 
        use_augmentation: bool = True,
        val_chroms: Optional[Set[str]] = None,
        split_by_chrom: bool = True,
        use_log1p: bool = True
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path) if parquet_path else None
        self.sequences_path = Path(sequences_path) if sequences_path else None
        self.variants_path = Path(variants_path) if variants_path else None
        self.mode = mode
        self.max_samples = max_samples
        self.use_augmentation = use_augmentation and (mode == "train")
        self.split_by_chrom = split_by_chrom
        self.val_chroms = val_chroms if val_chroms is not None else DEFAULT_VAL_CHROMS
        self.use_log1p = use_log1p

    def __iter__(self):
        if self.parquet_path and self.parquet_path.exists():
            yield from self._iter_parquet()
        elif self.sequences_path and self.sequences_path.exists() and self.variants_path and self.variants_path.exists():
            yield from self._iter_csv()
        else:
            raise FileNotFoundError(f"Neither dataset.parquet ({self.parquet_path}) nor CSV dataset files were found.")

    def _is_val_sample(self, chrom: str, global_idx: int) -> bool:
        if self.split_by_chrom and chrom:
            chrom_clean = chrom.upper().replace("CHR", "")
            val_clean = {c.upper().replace("CHR", "") for c in self.val_chroms}
            return chrom_clean in val_clean
        return (global_idx % 10 == 0)

    def _iter_parquet(self):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(self.parquet_path))
        global_idx = 0
        count = 0

        columns = ['chrom', 'ref_seq', 'alt_seq', 'maf']
        available_cols = pf.schema_arrow.names
        use_cols = [c for c in columns if c in available_cols]
        has_chrom = 'chrom' in use_cols

        # Fast Row Group pruning if chrom stats are available
        selected_rgs = []
        if self.split_by_chrom and has_chrom:
            val_clean = {c.upper().replace("CHR", "") for c in self.val_chroms}
            for i in range(pf.num_row_groups):
                rg_stats = pf.metadata.row_group(i).column(0).statistics
                if rg_stats and rg_stats.has_min_max:
                    c_min = str(rg_stats.min).upper().replace("CHR", "")
                    c_max = str(rg_stats.max).upper().replace("CHR", "")
                    is_val_rg = (c_min in val_clean or c_max in val_clean)
                    if self.mode == "val" and is_val_rg:
                        selected_rgs.append(i)
                    elif self.mode == "train" and not is_val_rg:
                        selected_rgs.append(i)
                else:
                    selected_rgs.append(i)

        row_groups_to_read = selected_rgs if (self.split_by_chrom and selected_rgs) else None

        for batch in pf.iter_batches(batch_size=10000, row_groups=row_groups_to_read, columns=use_cols):
            chroms = batch['chrom'].to_pylist() if has_chrom else [""] * batch.num_rows
            ref_seqs = batch['ref_seq'].to_pylist()
            alt_seqs = batch['alt_seq'].to_pylist()
            mafs = batch['maf'].to_pylist()

            for chrom, ref_seq, alt_seq, maf in zip(chroms, ref_seqs, alt_seqs, mafs):
                is_val = self._is_val_sample(chrom, global_idx)
                global_idx += 1

                if (self.mode == "val" and not is_val) or (self.mode == "train" and is_val):
                    continue

                if not ref_seq or not alt_seq:
                    continue

                # Deterministic zero-MAF downsampling for val, stochastic for train
                if maf == 0.0:
                    if self.mode == "val":
                        keep = (zlib.crc32(f"{ref_seq}_{alt_seq}".encode('utf-8')) % 100) < 15
                    else:
                        keep = random.random() < 0.15
                    if not keep:
                        continue

                if self.use_augmentation and random.random() < 0.5:
                    ref_seq = reverse_complement(ref_seq)
                    alt_seq = reverse_complement(alt_seq)

                x_ref = one_hot_encode(ref_seq)
                x_alt = one_hot_encode(alt_seq)
                x = torch.cat([x_ref, x_alt], dim=0)
                target_val = math.log1p(float(maf) * 10.0) if self.use_log1p else float(maf)
                y = torch.tensor([target_val], dtype=torch.float32)

                yield x, y

                count += 1
                if self.max_samples > 0 and count >= self.max_samples:
                    return

    def _iter_csv(self):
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
                chrom = seq_row[0].strip()
                
                is_val = self._is_val_sample(chrom, global_idx)
                global_idx += 1
                
                if (self.mode == "val" and not is_val) or (self.mode == "train" and is_val):
                    continue
                
                maf = parse_maf(var_row[6])
                ref_seq = seq_row[3]
                alt_seq = seq_row[4]
                if not ref_seq or not alt_seq:
                    continue

                if maf == 0.0:
                    if self.mode == "val":
                        keep = (zlib.crc32(f"{ref_seq}_{alt_seq}".encode('utf-8')) % 100) < 15
                    else:
                        keep = random.random() < 0.15
                    if not keep:
                        continue
                
                if self.use_augmentation and random.random() < 0.5:
                    ref_seq = reverse_complement(ref_seq)
                    alt_seq = reverse_complement(alt_seq)
                
                x_ref = one_hot_encode(ref_seq)
                x_alt = one_hot_encode(alt_seq)
                x = torch.cat([x_ref, x_alt], dim=0)
                target_val = math.log1p(float(maf) * 10.0) if self.use_log1p else float(maf)
                y = torch.tensor([target_val], dtype=torch.float32)
                
                yield x, y
                
                count += 1
                if self.max_samples > 0 and count >= self.max_samples:
                    break
        finally:
            seq_file.close()
            var_file.close()
