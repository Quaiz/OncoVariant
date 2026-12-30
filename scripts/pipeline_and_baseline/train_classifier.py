#!/usr/bin/env python
"""
Train DNA ClinVar Pathogenicity Classifier using real ClinVar Curated Variants.
Implements chromosome-level splitting (Train: Chr 1-20 excl 8-9, Val: Chr 8-9, Test: Chr 21-22)
to ensure zero sequence context leakage.
"""
import os
import sys
import math
import random
import sqlite3
import logging
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pyfaidx import Fasta
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

# Add current folder to path
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader
import genomics_utils as utils

import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

def setup_logger(logs_dir: Path):
    logs_dir.mkdir(exist_ok=True)
    log_file = logs_dir / "train_classifier.log"
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

def load_clinvar_samples(
    clinvar_db_path: Path, 
    fasta_path: Path, 
    chroms: List[str], 
    limit_per_class: int = 5000
) -> List[Tuple[str, str, float]]:
    """
    Extract balanced Pathogenic (label=1.0) and Benign (label=0.0) variants from ClinVar
    for specified chromosomes.
    """
    logging.info(f"Querying ClinVar variants for chromosomes: {chroms}...")
    fasta = Fasta(str(fasta_path))
    conn = sqlite3.connect(str(clinvar_db_path))
    cursor = conn.cursor()
    
    placeholders = ",".join(["?"] * len(chroms))
    
    # 1. Pathogenic variants
    query_pathogenic = f"""
        SELECT chrom, pos, ref, alt FROM clinvar 
        WHERE chrom IN ({placeholders})
          AND (clinical_significance LIKE '%Pathogenic%' OR clinical_significance LIKE '%pathogenic%')
          AND clinical_significance NOT LIKE '%Conflicting%'
        LIMIT ?
    """
    cursor.execute(query_pathogenic, chroms + [limit_per_class * 2])
    path_rows = cursor.fetchall()
    
    # 2. Benign variants
    query_benign = f"""
        SELECT chrom, pos, ref, alt FROM clinvar 
        WHERE chrom IN ({placeholders})
          AND (clinical_significance LIKE '%Benign%' OR clinical_significance LIKE '%benign%')
          AND clinical_significance NOT LIKE '%Conflicting%'
        LIMIT ?
    """
    cursor.execute(query_benign, chroms + [limit_per_class * 2])
    benign_rows = cursor.fetchall()
    conn.close()
    
    samples = []
    
    # Process pathogenic
    p_count = 0
    for chrom, pos, ref, alt in path_rows:
        if len(ref) > 10 or len(alt) > 10:
            continue
        ref_seq, alt_seq = utils.get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq and len(ref_seq) == 101 and len(alt_seq) == 101:
            samples.append((ref_seq, alt_seq, 1.0))
            p_count += 1
            if p_count >= limit_per_class:
                break
                
    # Process benign
    b_count = 0
    for chrom, pos, ref, alt in benign_rows:
        if len(ref) > 10 or len(alt) > 10:
            continue
        ref_seq, alt_seq = utils.get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq and len(ref_seq) == 101 and len(alt_seq) == 101:
            samples.append((ref_seq, alt_seq, 0.0))
            b_count += 1
            if b_count >= p_count: # Balance 1:1
                break
                
    logging.info(f"Loaded {p_count} Pathogenic and {b_count} Benign samples for chroms {chroms}.")
    random.shuffle(samples)
    return samples

class PathogenicityDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, str, float]], use_augmentation: bool = False):
        self.samples = samples
        self.use_augmentation = use_augmentation
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        ref_seq, alt_seq, label = self.samples[idx]
        
        if self.use_augmentation and random.random() < 0.5:
            ref_seq = utils.reverse_complement(ref_seq)
            alt_seq = utils.reverse_complement(alt_seq)
            
        x_ref = ds_loader.one_hot_encode(ref_seq)
        x_alt = ds_loader.one_hot_encode(alt_seq)
        x = torch.cat([x_ref, x_alt], dim=0)
        y = torch.tensor([label], dtype=torch.float32)
        return x, y

def main():
    config = cfg_loader.load_config("configs/config.yaml")
    base_dir = Path(config.paths.base_dir)
    clinvar_db_path = base_dir / "data" / "clinvar.db"
    fasta_path = base_dir / config.paths.fasta_file
    models_dir = base_dir / config.paths.models_dir
    logs_dir = base_dir / config.paths.logs_dir
    
    setup_logger(logs_dir)
    logging.info("--- Starting DNA ClinVar Pathogenicity Classifier Training ---")
    
    if not clinvar_db_path.exists():
        logging.error(f"ClinVar database not found at {clinvar_db_path}! Please run code/09_download_clinvar.py first.")
        sys.exit(1)
        
    # Chromosome-level split
    train_chroms = [str(c) for c in range(1, 21) if c not in (8, 9)]
    val_chroms = ['8', '9']
    
    train_samples = load_clinvar_samples(clinvar_db_path, fasta_path, train_chroms, limit_per_class=4000)
    val_samples = load_clinvar_samples(clinvar_db_path, fasta_path, val_chroms, limit_per_class=1000)
    
    logging.info(f"Total training pairs: {len(train_samples)} | Validation pairs: {len(val_samples)}")
    
    train_dataset = PathogenicityDataset(train_samples, use_augmentation=True)
    val_dataset = PathogenicityDataset(val_samples, use_augmentation=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using compute device: {device}")
    
    model = DNAModel(
        seq_len=config.model.seq_len,
        num_classes=1,
        conv_channels=config.model.conv_channels,
        conv_kernel=config.model.conv_kernel,
        lstm_hidden=config.model.lstm_hidden,
        dropout=config.model.dropout,
        in_channels=8,
        scale_output=1.0
    ).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    epochs = 6
    best_auc = 0.0
    checkpoint_path = models_dir / "best_classifier.pth"
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_steps = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            
            outputs, _ = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_steps += 1
            pbar.set_postfix(loss=f"{train_loss / train_steps:.4f}")
            
        # Validation
        model.eval()
        val_loss = 0.0
        val_steps = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs, _ = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                val_steps += 1
                all_preds.extend(outputs.cpu().numpy().tolist())
                all_targets.extend(batch_y.cpu().numpy().tolist())
                
        val_loss /= max(1, val_steps)
        all_preds = np.array(all_preds).squeeze()
        all_targets = np.array(all_targets).squeeze()
        
        auc = roc_auc_score(all_targets, all_preds)
        auprc = average_precision_score(all_targets, all_preds)
        f1 = f1_score(all_targets, (all_preds > 0.5).astype(float))
        
        logging.info(
            f"Epoch {epoch}/{epochs} | Val Loss: {val_loss:.4f} | "
            f"AUC-ROC: {auc:.4f} | AUPRC: {auprc:.4f} | F1: {f1:.4f}"
        )
        
        if auc > best_auc:
            best_auc = auc
            logging.info(f"AUC improved to {best_auc:.4f}. Saving checkpoint to {checkpoint_path}...")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': auc,
                'val_auprc': auprc
            }, checkpoint_path)
            
    logging.info("--- Classifier Training Finished Successfully ---")

if __name__ == "__main__":
    main()
