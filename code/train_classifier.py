#!/usr/bin/env python
"""
Train DNA ClinVar Pathogenicity Classifier using Chromosome-Matched (Chr 5 & 7) Variants.
This avoids data leakage/shortcut learning and trains a scientifically robust classifier.
"""
import os
import sys
import math
import random
import sqlite3
import logging
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pyfaidx import Fasta
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

# Add current folder to path to allow absolute imports
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

# Import model architecture
import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

# Setup Logging
def setup_logger(logs_dir: Path):
    logs_dir.mkdir(exist_ok=True)
    log_file = logs_dir / "train_classifier.log"
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

def get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand="+"):
    """Extract 101bp context sequence around mutation."""
    try:
        chrom_key = chrom if chrom.startswith("chr") else f"chr{chrom}"
        if chrom_key not in fasta:
            chrom_key = chrom.replace("chr", "")
            if chrom_key not in fasta:
                return None, None
                
        seq_len = 101
        half_len = seq_len // 2
        
        center = pos
        start_pos = max(1, center - half_len)
        end_pos = start_pos + seq_len - 1
        
        ref_seq = str(fasta[chrom_key][start_pos-1:end_pos]).upper()
        if len(ref_seq) < seq_len:
            return None, None
            
        rel_pos = center - start_pos
        alt_seq = ref_seq[:rel_pos] + alt + ref_seq[rel_pos + len(ref):]
        
        if len(alt_seq) < seq_len:
            alt_seq = (alt_seq + "N" * seq_len)[:seq_len]
            
        if strand == "-":
            ref_seq = ds_loader.reverse_complement(ref_seq)
            alt_seq = ds_loader.reverse_complement(alt_seq)
            
        return ref_seq, alt_seq
    except Exception:
        return None, None

def collect_matched_benign_variants(sequences_path, variants_path, limit=1185):
    logging.info("Collecting chromosome-matched benign variants (Chr 5 & 7) from GVF...")
    
    # Pre-calculated byte offsets for Chr 5 and Chr 7 start positions
    offsets = [
        (6903193095, 7646573254), # Chr 5 (s_offset, v_offset)
        (9723068908, 10774207656)  # Chr 7 (s_offset, v_offset)
    ]
    
    benign_samples = []
    limit_per_offset = limit // len(offsets) + 1
    
    for s_off, v_off in offsets:
        s_file = open(sequences_path, "r", encoding="utf-8")
        v_file = open(variants_path, "r", encoding="utf-8")
        
        s_file.seek(s_off)
        v_file.seek(v_off)
        
        # Align to start of next line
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
                        benign_samples.append((ref_seq, alt_seq, 0.0))
                        count += 1
                        
        s_file.close()
        v_file.close()
        
    logging.info(f"Successfully collected {len(benign_samples)} matched benign samples.")
    return benign_samples[:limit]

def collect_matched_pathogenic_variants(clinvar_db_path, fasta_path):
    logging.info("Collecting pathogenic variants on Chr 5 & 7 from ClinVar...")
    fasta = Fasta(str(fasta_path))
    
    conn = sqlite3.connect(str(clinvar_db_path))
    cursor = conn.cursor()
    cursor.execute("SELECT chrom, pos, ref, alt FROM clinvar WHERE clinical_significance IN ('Pathogenic', 'Likely Pathogenic') AND chrom IN ('5', '7')")
    rows = cursor.fetchall()
    conn.close()
    
    pathogenic_samples = []
    for chrom, pos, ref, alt in rows:
        ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, pos + len(ref) - 1, ref, alt)
        if ref_seq and alt_seq:
            pathogenic_samples.append((ref_seq, alt_seq, 1.0))
            
    logging.info(f"Successfully collected {len(pathogenic_samples)} pathogenic samples.")
    return pathogenic_samples

class PathogenicityDataset(Dataset):
    def __init__(self, samples, use_augmentation=False):
        self.samples = samples
        self.use_augmentation = use_augmentation
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        ref_seq, alt_seq, label = self.samples[idx]
        
        if self.use_augmentation and random.random() < 0.5:
            ref_seq = ds_loader.reverse_complement(ref_seq)
            alt_seq = ds_loader.reverse_complement(alt_seq)
            
        x_ref = ds_loader.one_hot_encode(ref_seq)
        x_alt = ds_loader.one_hot_encode(alt_seq)
        x = torch.cat([x_ref, x_alt], dim=0)
        
        y = torch.tensor([label], dtype=torch.float32)
        return x, y

def main():
    config = cfg_loader.load_config("configs/config.yaml")
    base_dir = Path(config.paths.base_dir)
    sequences_path = base_dir / config.paths.sequences_csv
    variants_path = base_dir / config.paths.filtered_variants_csv
    clinvar_db_path = base_dir / "data" / "clinvar.db"
    fasta_path = base_dir / config.paths.fasta_file
    models_dir = base_dir / config.paths.models_dir
    logs_dir = base_dir / config.paths.logs_dir
    
    setup_logger(logs_dir)
    logging.info("--- Starting DNA Pathogenicity Classifier Training (Chromosome-Matched Mode) ---")
    
    # 1. Collect matched datasets
    pathogenic = collect_matched_pathogenic_variants(clinvar_db_path, fasta_path)
    benign = collect_matched_benign_variants(sequences_path, variants_path, limit=len(pathogenic))
    
    # Balance and Split
    random.shuffle(pathogenic)
    random.shuffle(benign)
    
    split_p = int(len(pathogenic) * 0.8)
    split_b = int(len(benign) * 0.8)
    
    train_samples = pathogenic[:split_p] + benign[:split_b]
    val_samples = pathogenic[split_p:] + benign[split_b:]
    
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    
    logging.info(f"Train samples: {len(train_samples)} | Validation samples: {len(val_samples)}")
    
    train_dataset = PathogenicityDataset(train_samples, use_augmentation=True)
    val_dataset = PathogenicityDataset(val_samples, use_augmentation=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # 2. Instantiate model for classification (output scaled to 1.0 for probabilities)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    
    epochs = 8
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
                
        val_loss /= val_steps
        all_preds = np.array(all_preds).squeeze()
        all_targets = np.array(all_targets).squeeze()
        
        auc = roc_auc_score(all_targets, all_preds)
        auprc = average_precision_score(all_targets, all_preds)
        
        bin_preds = (all_preds > 0.5).astype(float)
        f1 = f1_score(all_targets, bin_preds)
        
        logging.info(f"Epoch {epoch}/{epochs} | Val Loss: {val_loss:.4f} | AUC-ROC: {auc:.4f} | AUPRC: {auprc:.4f} | F1-Score: {f1:.4f}")
        
        if auc > best_auc:
            best_auc = auc
            logging.info(f"AUC improved. Saving classifier model to {checkpoint_path}...")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': auc,
                'val_auprc': auprc
            }, checkpoint_path)
            
    logging.info("--- Classifier Training Completed successfully! ---")

if __name__ == "__main__":
    main()
