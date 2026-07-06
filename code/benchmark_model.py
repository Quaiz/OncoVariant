#!/usr/bin/env python
"""
Genomic Deep Learning Model Benchmark Tool.
Evaluates the trained DNAModel on:
1. Regression metrics (MAF prediction) on validation dataset.
2. Pathogenicity classification metrics (Pathogenic vs Benign) against ClinVar annotations.
3. Baseline comparisons.
"""
import os
import sys
import sqlite3
import random
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

def get_flanking_sequences(fasta, chrom, start, end, ref, alt, strand="+"):
    if chrom not in fasta:
        if f"chr{chrom}" in fasta:
            chrom = f"chr{chrom}"
        else:
            return None, None
    chrom_seq = fasta[chrom]
    chrom_len = len(chrom_seq)
    
    left_start = max(1, start - 50)
    left_flank = str(chrom_seq[left_start - 1: start - 1])
    if len(left_flank) < 50:
        left_flank = 'N' * (50 - len(left_flank)) + left_flank
        
    right_end = min(chrom_len, end + 50)
    right_flank = str(chrom_seq[end: right_end])
    if len(right_flank) < 50:
        right_flank = right_flank + 'N' * (50 - len(right_flank))
        
    ref_seq = left_flank + ref + right_flank
    alt_seq = left_flank + alt + right_flank
    
    if strand == '-':
        ref_seq = str(Seq(ref_seq).reverse_complement())
        alt_seq = str(Seq(alt_seq).reverse_complement())
        
    return ref_seq, alt_seq

def main():
    config = cfg_loader.load_config()
    base_dir = Path(config.paths.base_dir)
    
    # Check paths
    checkpoint_path = base_dir / config.paths.models_dir / "best_model.pth"
    fasta_path = base_dir / config.paths.fasta_file
    clinvar_db_path = base_dir / "data" / "clinvar.db"
    sequences_path = base_dir / config.paths.sequences_csv
    variants_path = base_dir / config.paths.filtered_variants_csv
    
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        sys.exit(1)
        
    # 1. Load Model
    print("Loading DNAModel...")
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
    
    # 2. Evaluate Regression Metrics
    print("Evaluating Regression (MAF Prediction) on validation set...")
    val_dataset = ds_loader.DNAStreamingDataset(
        sequences_path, variants_path, mode="val", max_samples=1000, use_augmentation=False
    )
    val_loader = DataLoader(val_dataset, batch_size=64, num_workers=0)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            outputs, _ = model(batch_x)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_y.numpy())
            
    preds = np.concatenate(all_preds).squeeze()
    targets = np.concatenate(all_targets).squeeze()
    
    # Compute Regression Metrics
    pearson_val, _ = pearsonr(preds, targets)
    spearman_val, _ = spearmanr(preds, targets)
    r2 = r2_score(targets, preds)
    mae = mean_absolute_error(targets, preds)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    
    # Huber Loss emulation (delta=1.0)
    diff = np.abs(targets - preds)
    huber = np.where(diff <= 1.0, 0.5 * (diff**2), diff - 0.5)
    huber_loss_val = np.mean(huber)
    
    print("\n" + "="*50)
    print("REGRESSION METRICS (MAF Prediction on Test Set)")
    print("="*50)
    print(f"Huber Loss:             {huber_loss_val:.4f}")
    print(f"Pearson Correlation (r): {pearson_val:.4f}")
    print(f"Spearman Rank (rho):     {spearman_val:.4f}")
    print(f"R-squared (R2):          {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    
    # 3. Evaluate Pathogenicity Classification (ClinVar vs Benign)
    print("\nPreparing pathogenicity validation dataset...")
    if not clinvar_db_path.exists() or not fasta_path.exists():
        print("ClinVar DB or FASTA reference missing. Skipping Classification Benchmarks.")
        return
        
    from pyfaidx import Fasta
    fasta = Fasta(str(fasta_path))
    
    # Query pathogenic variants from ClinVar (Chr 5 & 7)
    conn = sqlite3.connect(str(clinvar_db_path))
    cursor = conn.cursor()
    cursor.execute("SELECT chrom, pos, ref, alt FROM clinvar WHERE clinical_significance IN ('Pathogenic', 'Likely Pathogenic') AND chrom IN ('5', '7') LIMIT 250")
    pathogenic_raw = cursor.fetchall()
    conn.close()
    
    # Extract benign polymorphisms from Chr 5 & 7 using GVF byte offsets
    offsets = [
        (6903193095, 7646573254), # Chr 5
        (9723068908, 10774207656)  # Chr 7
    ]
    benign_rows = []
    limit_per_offset = 250 // len(offsets) + 1
    
    for s_off, v_off in offsets:
        s_file = open(sequences_path, "r", encoding="utf-8")
        v_file = open(variants_path, "r", encoding="utf-8")
        
        s_file.seek(s_off)
        v_file.seek(v_off)
        
        s_file.readline()
        v_file.readline()
        
        count = 0
        while count < limit_per_offset:
            s_line = s_file.readline()
            v_line = v_file.readline()
            if not s_line or not v_line:
                break
            v_parts = v_line.split(",")
            chrom = v_parts[0].strip().replace('"', '').replace("'", "")
            if chrom not in ('5', '7'):
                break
            maf = ds_loader.parse_maf(v_parts[6])
            if maf > 0.01:
                s_parts = s_line.split(",")
                if len(s_parts) >= 5:
                    ref_seq = s_parts[3].strip().replace('"', '').replace("'", "")
                    alt_seq = s_parts[4].strip().replace('"', '').replace("'", "")
                    if ref_seq and alt_seq:
                        benign_rows.append((ref_seq, alt_seq))
                        count += 1
        s_file.close()
        v_file.close()
        
    # Build evaluation dataset
    eval_samples = [] # tuples: (ref_seq, alt_seq, label) where label=1 (pathogenic), 0 (benign)
    
    for chrom, pos, ref, alt in pathogenic_raw:
        ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq:
            eval_samples.append((ref_seq, alt_seq, 1))
            
    for ref_seq, alt_seq in benign_rows[:len(pathogenic_raw)]:
        eval_samples.append((ref_seq, alt_seq, 0))
        
    random.shuffle(eval_samples)
    print(f"Assembled {len(eval_samples)} pathogenicity test cases.")
    
    if len(eval_samples) == 0:
        print("No valid evaluation samples assembled. Skipping classification benchmark.")
        return
        
    # Get predictions
    scores = []
    y_true = []
    
    for ref_seq, alt_seq, label in eval_samples:
        x_ref = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
        x_alt = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
        ref_input = torch.cat([x_ref, x_ref], dim=1)
        alt_input = torch.cat([x_ref, x_alt], dim=1)
        
        with torch.no_grad():
            out_ref, _ = model(ref_input)
            out_alt, _ = model(alt_input)
            
        ves = abs(out_ref.item() - out_alt.item())
        scores.append(ves)
        y_true.append(label)
        
    y_true = np.array(y_true)
    scores = np.array(scores)
    
    # Compute Classification Metrics for Regression Model (using VES)
    auc_roc = roc_auc_score(y_true, scores)
    auprc = average_precision_score(y_true, scores)
    threshold = 0.02
    y_pred = (scores > threshold).astype(int)
    _, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print("\n" + "="*50)
    print("REGRESSION MODEL VES AS PATHOGENICITY PREDICTOR")
    print("="*50)
    print(f"Area Under ROC (AUC-ROC):  {auc_roc:.4f}")
    print(f"Average Precision (AUPRC): {auprc:.4f}")
    print(f"Threshold Evaluated:       VES > {threshold}")
    print(f"Sensitivity (Recall):       {recall:.4f}")
    print(f"Specificity:                {specificity:.4f}")
    print(f"F1-Score:                   {f1:.4f}")
    print("="*50)
    
    # Load and Evaluate dedicated Pathogenicity Classifier model
    classifier_path = base_dir / "models" / "best_classifier.pth"
    if classifier_path.exists():
        print(f"\nLoading Pathogenicity Classifier model from {classifier_path}...")
        model_cls = DNAModel(
            seq_len=config.model.seq_len,
            num_classes=1,
            conv_channels=config.model.conv_channels,
            conv_kernel=config.model.conv_kernel,
            lstm_hidden=config.model.lstm_hidden,
            dropout=config.model.dropout,
            in_channels=8,
            scale_output=1.0
        ).to(device)
        checkpoint_cls = torch.load(classifier_path, map_location=device, weights_only=True)
        model_cls.load_state_dict(checkpoint_cls['model_state_dict'])
        model_cls.eval()
        
        scores_cls = []
        for ref_seq, alt_seq, label in eval_samples:
            x_ref = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
            x_alt = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
            alt_input = torch.cat([x_ref, x_alt], dim=1)
            
            with torch.no_grad():
                out, _ = model_cls(alt_input)
            scores_cls.append(out.item())
            
        scores_cls = np.array(scores_cls)
        auc_roc_cls = roc_auc_score(y_true, scores_cls)
        auprc_cls = average_precision_score(y_true, scores_cls)
        threshold_cls = 0.5
        y_pred_cls = (scores_cls > threshold_cls).astype(int)
        
        _, recall_cls, f1_cls, _ = precision_recall_fscore_support(y_true, y_pred_cls, average='binary', zero_division=0)
        tn_cls = np.sum((y_true == 0) & (y_pred_cls == 0))
        fp_cls = np.sum((y_true == 0) & (y_pred_cls == 1))
        specificity_cls = tn_cls / (tn_cls + fp_cls) if (tn_cls + fp_cls) > 0 else 0
        
        print("\n" + "="*50)
        print("DEDICATED PATHOGENICITY CLASSIFIER MODEL PERFORMANCE")
        print("="*50)
        print(f"Area Under ROC (AUC-ROC):  {auc_roc_cls:.4f}")
        print(f"Average Precision (AUPRC): {auprc_cls:.4f}")
        print(f"Threshold Evaluated:       Score > {threshold_cls}")
        print(f"Sensitivity (Recall):       {recall_cls:.4f}")
        print(f"Specificity:                {specificity_cls:.4f}")
        print(f"F1-Score:                   {f1_cls:.4f}")
        print("="*50)
        
        # Baseline comparison
        print("\nBaseline Comparison against Random/Naive Predictor:")
        print(f"- Naive Model AUC-ROC:   0.5000 | AUPRC: 0.5000")
        print(f"- Classifier AUC-ROC:    {auc_roc_cls:.4f} ({((auc_roc_cls - 0.5)/0.5)*100:+.1f}% improvement)")
        print(f"- Classifier AUPRC:      {auprc_cls:.4f} ({((auprc_cls - 0.5)/0.5)*100:+.1f}% improvement)")

if __name__ == "__main__":
    main()
