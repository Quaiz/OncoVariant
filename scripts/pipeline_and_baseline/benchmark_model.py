#!/usr/bin/env python
"""
Genomic Deep Learning Model Benchmark Tool.
Evaluates the trained DNAModel and Pathogenicity Classifier on independent held-out datasets:
1. Regression metrics (MAF prediction) on validation dataset (Chr 8 & 9).
2. Pathogenicity classification metrics (Pathogenic vs Benign) on strictly held-out test chromosomes (Chr 21 & 22)
   with ZERO data leakage from training or validation.
3. Rigorous baseline comparisons against naive models.
"""
import os
import sys
import sqlite3
import random
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    precision_recall_fscore_support, 
    mean_squared_error, 
    mean_absolute_error, 
    r2_score
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pyfaidx import Fasta

sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader
import genomics_utils as utils

import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

def main():
    config = cfg_loader.load_config()
    base_dir = Path(config.paths.base_dir)
    
    checkpoint_path = base_dir / config.paths.models_dir / "best_model.pth"
    fasta_path = base_dir / config.paths.fasta_file
    clinvar_db_path = base_dir / "data" / "clinvar.db"
    parquet_path = base_dir / getattr(config.paths, "dataset_parquet", "processed/dataset.parquet")
    sequences_path = base_dir / config.paths.sequences_csv
    variants_path = base_dir / config.paths.filtered_variants_csv
    
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        print("Please train the regression model first (python code/05_train.py).")
        sys.exit(1)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Benchmark on device: {device}")
    
    # 1. Load Regression Model
    print("\n--- 1. Loading Regression Model (MAF Predictor) ---")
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
    print(f"Loaded regression model from epoch {checkpoint.get('epoch', '?')} (Val Loss: {checkpoint.get('val_loss', 0):.4f})")
    
    # 2. Evaluate Regression Metrics on Validation Split (Chr 8 & 9)
    print("\nEvaluating Regression (MAF Prediction) on held-out validation set...")
    val_dataset = ds_loader.DNAStreamingDataset(
        parquet_path=parquet_path,
        sequences_path=sequences_path,
        variants_path=variants_path,
        mode="val",
        max_samples=2000,
        use_augmentation=False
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
            
    if all_preds:
        preds = np.concatenate(all_preds).squeeze()
        targets = np.concatenate(all_targets).squeeze()
        
        pearson_val, _ = pearsonr(preds, targets) if np.var(preds) > 1e-8 and np.var(targets) > 1e-8 else (0.0, 1.0)
        spearman_val, _ = spearmanr(preds, targets) if np.var(preds) > 1e-8 and np.var(targets) > 1e-8 else (0.0, 1.0)
        r2 = r2_score(targets, preds)
        mae = mean_absolute_error(targets, preds)
        rmse = np.sqrt(mean_squared_error(targets, preds))
        
        # Baseline comparison: predicting target mean
        mean_pred = np.full_like(targets, np.mean(targets))
        mean_mae = mean_absolute_error(targets, mean_pred)
        mean_rmse = np.sqrt(mean_squared_error(targets, mean_pred))
        
        diff = np.abs(targets - preds)
        huber = np.where(diff <= 1.0, 0.5 * (diff**2), diff - 0.5)
        huber_loss_val = np.mean(huber)
        
        print("="*60)
        print("REGRESSION METRICS (MAF Prediction on Held-Out Validation)")
        print("="*60)
        print(f"Sample Count Evaluated:     {len(targets):,}")
        print(f"Huber Loss:                 {huber_loss_val:.4f}")
        print(f"Pearson Correlation (r):     {pearson_val:.4f}")
        print(f"Spearman Rank (rho):         {spearman_val:.4f}")
        print(f"R-squared (R2):              {r2:.4f}")
        print(f"Mean Absolute Error (MAE):   {mae:.4f} (Baseline Mean Predictor: {mean_mae:.4f})")
        print(f"Root Mean Squared (RMSE):    {rmse:.4f} (Baseline Mean Predictor: {mean_rmse:.4f})")
        print("="*60)
    else:
        print("Notice: No validation regression samples found. Check dataset path.")

    # 3. Pathogenicity Classification Benchmark on Strictly Independent Test Chromosomes (Chr 21 & 22)
    print("\n--- 2. Pathogenicity Classification Benchmark (Zero Leakage, Test Chr 21 & 22) ---")
    if not clinvar_db_path.exists() or not fasta_path.exists():
        print("ClinVar DB or FASTA reference missing. Skipping Pathogenicity Benchmark.")
        return
        
    fasta = Fasta(str(fasta_path))
    test_chroms = ['21', '22']
    
    conn = sqlite3.connect(str(clinvar_db_path))
    cursor = conn.cursor()
    
    # Query 500 Pathogenic and 500 Benign from test chromosomes (Chr 21 & 22)
    cursor.execute("""
        SELECT chrom, pos, ref, alt FROM clinvar 
        WHERE chrom IN ('21', '22')
          AND (clinical_significance LIKE '%Pathogenic%' OR clinical_significance LIKE '%pathogenic%')
          AND clinical_significance NOT LIKE '%Conflicting%'
        LIMIT 600
    """)
    pathogenic_raw = cursor.fetchall()
    
    cursor.execute("""
        SELECT chrom, pos, ref, alt FROM clinvar 
        WHERE chrom IN ('21', '22')
          AND (clinical_significance LIKE '%Benign%' OR clinical_significance LIKE '%benign%')
          AND clinical_significance NOT LIKE '%Conflicting%'
        LIMIT 600
    """)
    benign_raw = cursor.fetchall()
    conn.close()
    
    test_samples = []
    p_added = 0
    for chrom, pos, ref, alt in pathogenic_raw:
        if len(ref) > 10 or len(alt) > 10:
            continue
        ref_seq, alt_seq = utils.get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq and len(ref_seq) == 101 and len(alt_seq) == 101:
            test_samples.append((ref_seq, alt_seq, 1.0))
            p_added += 1
            if p_added >= 500:
                break
                
    b_added = 0
    for chrom, pos, ref, alt in benign_raw:
        if len(ref) > 10 or len(alt) > 10:
            continue
        ref_seq, alt_seq = utils.get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq and len(ref_seq) == 101 and len(alt_seq) == 101:
            test_samples.append((ref_seq, alt_seq, 0.0))
            b_added += 1
            if b_added >= p_added:
                break
                
    random.seed(42)
    random.shuffle(test_samples)
    print(f"Assembled {len(test_samples)} strictly held-out test cases on Chr 21 & 22 ({p_added} Pathogenic, {b_added} Benign).")
    
    if len(test_samples) == 0:
        print("No valid test samples assembled.")
        return
        
    y_true = np.array([s[2] for s in test_samples])
    
    # Benchmark A: VES from Regression Model
    scores_ves = []
    for ref_seq, alt_seq, _ in test_samples:
        x_ref = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
        x_alt = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
        ref_input = torch.cat([x_ref, x_ref], dim=1)
        alt_input = torch.cat([x_ref, x_alt], dim=1)
        with torch.no_grad():
            out_ref, _ = model(ref_input)
            out_alt, _ = model(alt_input)
        scores_ves.append(abs(out_ref.item() - out_alt.item()))
    scores_ves = np.array(scores_ves)
    
    auc_ves = roc_auc_score(y_true, scores_ves)
    auprc_ves = average_precision_score(y_true, scores_ves)
    
    print("\n" + "="*60)
    print("VES (FROM REGRESSION MODEL) PATHOGENICITY TEST PERFORMANCE")
    print("="*60)
    print(f"Area Under ROC (AUC-ROC):   {auc_ves:.4f} (Random Baseline: 0.5000)")
    print(f"Average Precision (AUPRC):  {auprc_ves:.4f} (Random Baseline: 0.5000)")
    print("="*60)
    
    # Benchmark B: Dedicated Supervised Classifier Model
    classifier_path = base_dir / "models" / "best_classifier.pth"
    if classifier_path.exists():
        print(f"\nLoading Dedicated Classifier from {classifier_path}...")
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
        for ref_seq, alt_seq, _ in test_samples:
            x_ref = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
            x_alt = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
            alt_input = torch.cat([x_ref, x_alt], dim=1)
            with torch.no_grad():
                out, _ = model_cls(alt_input)
            scores_cls.append(out.item())
            
        scores_cls = np.array(scores_cls)
        auc_cls = roc_auc_score(y_true, scores_cls)
        auprc_cls = average_precision_score(y_true, scores_cls)
        y_pred = (scores_cls > 0.5).astype(int)
        
        _, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        print("\n" + "="*60)
        print("DEDICATED PATHOGENICITY CLASSIFIER (INDEPENDENT TEST SET)")
        print("="*60)
        print(f"Area Under ROC (AUC-ROC):   {auc_cls:.4f}")
        print(f"Average Precision (AUPRC):  {auprc_cls:.4f}")
        print(f"Sensitivity (Recall):        {recall:.4f}")
        print(f"Specificity:                 {specificity:.4f}")
        print(f"F1-Score:                    {f1:.4f}")
        print("="*60)
    else:
        print(f"\nNotice: {classifier_path} does not exist yet. Run 'python code/train_classifier.py' to train it.")

if __name__ == "__main__":
    main()
