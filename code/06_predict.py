#!/usr/bin/env python
"""
Predict variant effect score (VES) for a given genomic variant.
Reconstructs flanking context, passes ref and alt sequences to the trained model,
calculates the absolute difference in predictions, and outputs attention hotspots.
Synchronized with YAML configurations.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
from pyfaidx import Fasta
from Bio.Seq import Seq

# Add parent directory of this file to PYTHONPATH
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

# Import model architecture using importlib because of leading numbers
import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel
one_hot_encode = ds_loader.one_hot_encode

def get_flanking_sequences(fasta: Fasta, chrom: str, start: int, end: int, 
                           ref: str, alt: str, strand: str, flank_len: int = 50):
    """Extract and build ref_seq and alt_seq for a variant."""
    # Check chromosome in FASTA
    if chrom not in fasta:
        # Retry with prefix 'chr'
        if f"chr{chrom}" in fasta:
            chrom = f"chr{chrom}"
        else:
            raise KeyError(f"Chromosome {chrom} not found in reference genome.")
            
    chrom_seq = fasta[chrom]
    chrom_len = len(chrom_seq)
    
    # 1. Left Flanking Sequence
    left_start = max(1, start - flank_len)
    left_flank = str(chrom_seq[left_start - 1: start - 1])
    if len(left_flank) < flank_len:
        left_flank = 'N' * (flank_len - len(left_flank)) + left_flank
        
    # 2. Right Flanking Sequence
    right_end = min(chrom_len, end + 1 + flank_len)
    right_flank = str(chrom_seq[end: right_end])
    if len(right_flank) < flank_len:
        right_flank = right_flank + 'N' * (flank_len - len(right_flank))
        
    # Assemble
    ref_seq = left_flank + ref + right_flank
    alt_seq = left_flank + alt + right_flank
    
    # Strand aware complementation
    if strand == '-':
        ref_seq = str(Seq(ref_seq).reverse_complement())
        alt_seq = str(Seq(alt_seq).reverse_complement())
        
    return ref_seq, alt_seq

def main():
    parser = argparse.ArgumentParser(description="Predict DNA Variant Effect Score")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--chrom", type=str, default="1", help="Chromosome (e.g. 1, 2, X)")
    parser.add_argument("--pos", type=int, default=51478, help="1-based start position of variant")
    parser.add_argument("--ref", type=str, default="T", help="Reference allele")
    parser.add_argument("--alt", type=str, default="A", help="Alternate allele")
    parser.add_argument("--strand", type=str, default="+", choices=["+", "-"], help="Strand (+ or -)")
    args = parser.parse_args()

    # Load config
    config = cfg_loader.load_config(args.config)

    # Base paths
    base_dir = Path(config.paths.base_dir)
    fasta_path = base_dir / config.paths.fasta_file
    checkpoint_path = base_dir / config.paths.models_dir / "best_model.pth"

    # 1. Check if model is trained
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}.")
        print("Please run 05_train.py first to train and save the model.")
        return

    # 2. Load FASTA
    print("Loading FASTA reference genome index...")
    fasta = Fasta(str(fasta_path))
    print("Genome loaded successfully.")

    # 3. Build Sequences
    try:
        # Determine end based on ref length (1-based coordinate system)
        end = args.pos + len(args.ref) - 1
        ref_seq, alt_seq = get_flanking_sequences(
            fasta, args.chrom, args.pos, end, args.ref, args.alt, args.strand
        )
    except Exception as e:
        print(f"Error generating flanking sequences: {e}")
        return

    print("\n--- Input Variant ---")
    print(f"Variant: chr{args.chrom}:{args.pos} {args.ref}>{args.alt} (Strand: {args.strand})")
    print(f"Ref Sequence Context: {ref_seq}")
    print(f"Alt Sequence Context: {alt_seq}")

    # 4. Prepare Inputs for Model
    ref_tensor = one_hot_encode(ref_seq).unsqueeze(0)  # Shape: (1, 4, 101)
    alt_tensor = one_hot_encode(alt_seq).unsqueeze(0)  # Shape: (1, 4, 101)

    # 5. Load Model Checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DNAModel(
        seq_len=config.model.seq_len,
        num_classes=config.model.num_classes,
        conv_channels=config.model.conv_channels,
        conv_kernel=config.model.conv_kernel,
        lstm_hidden=config.model.lstm_hidden,
        dropout=config.model.dropout
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded trained model from epoch {checkpoint['epoch']} (Val Loss: {checkpoint['val_loss']:.4f})")

    # 6. Predict
    with torch.no_grad():
        ref_tensor, alt_tensor = ref_tensor.to(device), alt_tensor.to(device)
        
        ref_pred, ref_attn = model(ref_tensor)
        alt_pred, alt_attn = model(alt_tensor)
        
        ref_pred_val = ref_pred.item()
        alt_pred_val = alt_pred.item()
        
        # Calculate Variant Effect Score (VES)
        ves = abs(ref_pred_val - alt_pred_val)

    # 7. Print Results
    print("\n--- Model Predictions ---")
    # Convert predictions back from log-scale: log10(maf + 1e-5) -> 10^pred - 1e-5
    ref_maf = 10**ref_pred_val - 1e-5
    alt_maf = 10**alt_pred_val - 1e-5
    
    print(f"Predicted Ref Log-MAF: {ref_pred_val:.4f} (Approx MAF: {max(0.0, ref_maf):.6f})")
    print(f"Predicted Alt Log-MAF: {alt_pred_val:.4f} (Approx MAF: {max(0.0, alt_maf):.6f})")
    print(f"Variant Effect Score (VES): {ves:.6f}")

    # 8. Attention analysis (pooled 50 positions)
    # Get top 5 attention hotspots on the sequence
    ref_attn_np = ref_attn.squeeze().cpu().numpy()
    top_indices = np.argsort(ref_attn_np)[-5:][::-1]
    
    print("\n--- Attention Hotspots (Sequence regions the model focused on) ---")
    for rank, idx in enumerate(top_indices, 1):
        # Since MaxPool1d kernel=2, each pooled index represents 2 nucleotides in the 101bp sequence
        base_pos_start = idx * 2
        base_pos_end = base_pos_start + 1
        sub_seq = ref_seq[base_pos_start:base_pos_end+1]
        weight = ref_attn_np[idx]
        print(f"Rank {rank}: Positions {base_pos_start}-{base_pos_end} (Subseq: '{sub_seq}') - Attention Weight: {weight:.4f}")

if __name__ == "__main__":
    main()
