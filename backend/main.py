import os
import sys
import math
import time
import random
import sqlite3
import threading
from pathlib import Path
from typing import Optional, List
import numpy as np
import pandas as pd
from pyfaidx import Fasta
from Bio.Seq import Seq

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add code folder to path to reuse existing modules
sys.path.append(str(Path(__file__).resolve().parent.parent / "code"))

import config as cfg_loader
import dataset as ds_loader
import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

analyze_module = importlib.import_module("07_analyze_patient")
parse_vcf = analyze_module.parse_vcf
lookup_cancer_gene = analyze_module.lookup_cancer_gene
get_clinical_interpretation = analyze_module.get_clinical_interpretation

offspring_module = importlib.import_module("08_simulate_offspring")
PHARMACOGENOMICS_GENES = offspring_module.PHARMACOGENOMICS_GENES
CANCER_GENES = offspring_module.CANCER_GENES
LETHAL_X_GENES = offspring_module.LETHAL_X_GENES
lookup_gene_all = offspring_module.lookup_gene

# Setup FastAPI App
app = FastAPI(title="GenExpression & Cancer RNA API", version="1.0.0")

# CORS setup for Next.js (usually on port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load biological configurations
config = cfg_loader.load_config()
base_dir = Path(config.paths.base_dir)
fasta_path = base_dir / config.paths.fasta_file
checkpoint_path = base_dir / config.paths.models_dir / "best_model.pth"

# Lazy load FASTA genome to save startup time
_fasta = None

def get_fasta():
    global _fasta
    if _fasta is None:
        if not fasta_path.exists():
            raise FileNotFoundError(f"FASTA reference genome not found at {fasta_path}")
        _fasta = Fasta(str(fasta_path))
    return _fasta

# Helper: ClinVar Lookup
def query_clinvar(chrom: str, pos: int, ref: str, alt: str):
    db_path = base_dir / "data" / "clinvar.db"
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        chrom_clean = str(chrom).upper().replace("CHR", "")
        cursor.execute(
            "SELECT gene_symbol, clinical_significance, phenotype_list FROM clinvar WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
            (chrom_clean, pos, ref.upper(), alt.upper())
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            return {
                "gene_symbol": row[0],
                "clinical_significance": row[1],
                "phenotype_list": row[2]
            }
    except Exception as e:
        pass
    return None

# Helper: Flanking Sequence
def get_flanking_sequences(fasta, chrom, start, end, ref, alt, strand="+"):
    if chrom not in fasta:
        if f"chr{chrom}" in fasta:
            chrom = f"chr{chrom}"
        else:
            raise KeyError(f"Chromosome {chrom} not found in reference genome FASTA.")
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

# Helper VCF parser for genotype offspring screening
def parse_vcf_genotype_app(source_path):
    with open(source_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
            
    variants = []
    for line in lines:
        if line.startswith("#"):
            continue
        parts = line.strip().split("\t")
        if len(parts) < 9:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
        chrom = parts[0].upper().replace("CHR", "")
        pos = int(parts[1])
        vid = parts[2]
        ref = parts[3].upper()
        alt = parts[4].upper()
        
        fmt_parts = parts[8].split(":")
        gt_idx = fmt_parts.index("GT") if "GT" in fmt_parts else 0
        
        patient_parts = parts[9].split(":")
        gt = patient_parts[gt_idx] if len(patient_parts) > gt_idx else "0/0"
        gt = gt.replace("|", "/")
        
        if gt in ["0/0", "0"]:
            continue
            
        variants.append({
            "chrom": chrom,
            "pos": pos,
            "id": vid,
            "ref": ref,
            "alt": alt,
            "gt": gt
        })
    return variants

# Pydantic models
class TrainRequest(BaseModel):
    epochs: int = 5
    batch_size: int = 256
    max_train_samples: int = 10000
    max_val_samples: int = 2000

class OffspringSimRequest(BaseModel):
    father_vcf: str
    mother_vcf: str
    num_simulations: int = 200

def pearson_correlation_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Computes 1 - Pearson correlation coefficient in a differentiable way.
    Input shapes: x (batch_size, 1), y (batch_size, 1)
    """
    x = x.squeeze(-1)
    y = y.squeeze(-1)
    if x.size(0) <= 1:
        return torch.tensor(0.0, device=x.device)
    
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)
    
    x_diff = x - x_mean
    y_diff = y - y_mean
    
    x_std = torch.std(x)
    y_std = torch.std(y)
    if x_std < 1e-6 or y_std < 1e-6:
        return torch.tensor(0.0, device=x.device)
        
    numerator = torch.sum(x_diff * y_diff)
    denominator = torch.sqrt(torch.sum(x_diff ** 2) * torch.sum(y_diff ** 2) + 1e-8)
    
    r = numerator / denominator
    return 1.0 - r

# Global Training State
training_state = {
    "is_training": False,
    "current_epoch": 0,
    "total_epochs": 0,
    "history": [],
    "logs": [],
    "scatter_data": [],
    "batch_metrics": [],
    "error": None
}

def run_training_thread(req: TrainRequest):
    global training_state
    try:
        from scipy.stats import pearsonr, spearmanr
        
        training_state["is_training"] = True
        training_state["current_epoch"] = 0
        training_state["total_epochs"] = req.epochs
        training_state["history"] = []
        training_state["logs"] = []
        training_state["scatter_data"] = []
        training_state["batch_metrics"] = []
        training_state["error"] = None
        
        sequences_path = base_dir / config.paths.sequences_csv
        variants_path = base_dir / config.paths.filtered_variants_csv
        models_dir = base_dir / config.paths.models_dir
        models_dir.mkdir(exist_ok=True)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        training_state["logs"].append(f"Loading datasets on device: {device}...")
        train_dataset = ds_loader.DNAStreamingDataset(
            sequences_path, variants_path, mode="train", max_samples=req.max_train_samples, use_augmentation=config.training.use_augmentation
        )
        val_dataset = ds_loader.DNAStreamingDataset(
            sequences_path, variants_path, mode="val", max_samples=req.max_val_samples, use_augmentation=False
        )
        
        train_loader = DataLoader(train_dataset, batch_size=req.batch_size, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=req.batch_size, num_workers=0)
        
        model = DNAModel(
            seq_len=config.model.seq_len,
            num_classes=config.model.num_classes,
            conv_channels=config.model.conv_channels,
            conv_kernel=config.model.conv_kernel,
            lstm_hidden=config.model.lstm_hidden,
            dropout=config.model.dropout
        ).to(device)
        
        criterion = nn.HuberLoss(delta=1.0)
        optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
        
        use_amp = config.training.use_amp and (device.type == "cuda")
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        
        best_loss = float('inf')
        
        for epoch in range(1, req.epochs + 1):
            training_state["current_epoch"] = epoch
            
            # Train
            model.train()
            train_loss = 0.0
            train_steps = 0
            import time
            for batch_x, batch_y in train_loader:
                t0 = time.time()
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs, _ = model(batch_x)
                    huber = criterion(outputs, batch_y)
                    p_loss = pearson_correlation_loss(outputs, batch_y)
                    loss = huber + 0.5 * p_loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                t1 = time.time()
                elapsed = max(0.0001, t1 - t0)
                batch_speed = len(batch_x) / elapsed
                
                training_state["batch_metrics"].append({
                    "loss": float(loss.item()),
                    "speed": float(batch_speed)
                })
                if len(training_state["batch_metrics"]) > 60:
                    training_state["batch_metrics"].pop(0)
                    
                train_loss += loss.item()
                train_steps += 1
            epoch_train_loss = float(train_loss / max(1, train_steps))
            
            # Val
            model.eval()
            val_loss = 0.0
            val_steps = 0
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        outputs, _ = model(batch_x)
                        huber = criterion(outputs, batch_y)
                        p_loss = pearson_correlation_loss(outputs, batch_y)
                        loss = huber + 0.5 * p_loss
                    val_loss += loss.item()
                    val_steps += 1
                    all_preds.append(outputs.cpu().numpy())
                    all_targets.append(batch_y.cpu().numpy())
                    
            epoch_val_loss = float(val_loss / max(1, val_steps))
            preds_arr = np.concatenate(all_preds).squeeze()
            targets_arr = np.concatenate(all_targets).squeeze()
            
            if np.var(preds_arr) == 0 or np.var(targets_arr) == 0:
                val_pearson = 0.0
                val_spearman = 0.0
            else:
                val_pearson_raw, _ = pearsonr(preds_arr, targets_arr)
                val_spearman_raw, _ = spearmanr(preds_arr, targets_arr)
                val_pearson = float(val_pearson_raw)
                val_spearman = float(val_spearman_raw)
                
            if epoch_val_loss < best_loss:
                best_loss = epoch_val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': epoch_val_loss,
                }, models_dir / "best_model.pth")
                
            history_item = {
                "epoch": int(epoch),
                "train_loss": float(epoch_train_loss),
                "val_loss": float(epoch_val_loss),
                "pearson_r": float(val_pearson),
                "spearman_rho": float(val_spearman)
            }
            training_state["history"].append(history_item)
            
            # Sub-sample up to 150 points for scatter plot rendering in frontend
            scatter_pts = []
            num_points = min(len(preds_arr), 150)
            if num_points > 0:
                for i in range(num_points):
                    scatter_pts.append({
                        "x": float(preds_arr[i]),
                        "y": float(targets_arr[i])
                    })
            training_state["scatter_data"] = scatter_pts

            training_state["logs"].append(f"Epoch {epoch}/{req.epochs} - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Pearson r: {val_pearson:.4f}")
            
        training_state["logs"].append("Training completed and best model saved successfully!")
    except Exception as e:
        training_state["error"] = str(e)
        training_state["logs"].append(f"ERROR: {str(e)}")
    finally:
        training_state["is_training"] = False

# API routes
@app.get("/api/status")
def get_status():
    fasta_exists = fasta_path.exists()
    weights_exists = checkpoint_path.exists()
    clinvar_exists = (base_dir / "data" / "clinvar.db").exists()
    return {
        "fasta_exists": fasta_exists,
        "weights_exists": weights_exists,
        "clinvar_exists": clinvar_exists,
        "fasta_path": str(fasta_path),
        "weights_path": str(checkpoint_path)
    }

@app.get("/api/list-vcfs")
def list_vcfs():
    vcf_dir = base_dir / "data"
    vcfs = list(vcf_dir.glob("*.vcf")) + list(base_dir.glob("*.vcf"))
    return [str(p.name) for p in vcfs]

@app.post("/api/train")
def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    if training_state["is_training"]:
        raise HTTPException(status_code=400, detail="Mô hình đang được huấn luyện!")
    background_tasks.add_task(run_training_thread, req)
    return {"message": "Bắt đầu huấn luyện mô hình...", "status": "started"}

@app.get("/api/train/status")
def get_train_status():
    return training_state

@app.post("/api/analyze-patient")
async def analyze_patient_endpoint(
    selected_vcf: Optional[str] = Form(None),
    uploaded_vcf: Optional[UploadFile] = File(None)
):
    target_vcf_path = None
    if uploaded_vcf:
        temp_dir = base_dir / "data" / "temp"
        temp_dir.mkdir(exist_ok=True, parents=True)
        target_vcf_path = temp_dir / uploaded_vcf.filename
        with open(target_vcf_path, "wb") as f:
            f.write(await uploaded_vcf.read())
    elif selected_vcf:
        target_vcf_path = base_dir / "data" / selected_vcf
        if not target_vcf_path.exists():
            target_vcf_path = base_dir / selected_vcf
            
    if target_vcf_path is None or not target_vcf_path.exists():
        raise HTTPException(status_code=400, detail="Vui lòng tải lên hoặc chọn file VCF hợp lệ!")
        
    try:
        variants = parse_vcf(target_vcf_path)
        if not variants:
            return {"message": "File VCF không chứa bất kỳ biến thể hợp lệ nào.", "variants": []}
            
        fasta = get_fasta()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load Model
        model = DNAModel(
            seq_len=config.model.seq_len,
            num_classes=config.model.num_classes,
            conv_channels=config.model.conv_channels,
            conv_kernel=config.model.conv_kernel,
            lstm_hidden=config.model.lstm_hidden,
            dropout=config.model.dropout
        ).to(device)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail="Mô hình đã được cập nhật kiến trúc mới (Residual Blocks + Center Nucleotide). Vui lòng chạy huấn luyện mô hình ít nhất 1 Epoch để tạo checkpoint tương thích mới trước khi phân tích!"
            )
        model.eval()
        
        results = []
        prs_score = 0.0
        driver_hits = 0
        pathogenic_count = 0
        vus_count = 0
        
        for var in variants:
            chrom = var["chrom"]
            pos = var["pos"]
            ref = var["ref"]
            alt = var["alt"]
            
            clinvar_rec = query_clinvar(chrom, pos, ref, alt)
            gene_info = lookup_cancer_gene(chrom, pos)
            
            if not clinvar_rec and not gene_info:
                continue
                
            strand = "+"
            if gene_info and gene_info.get("strand", "+") == "-":
                strand = "-"
                
            try:
                end = pos + len(ref) - 1
                ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand)
                ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
                alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
                ref_input = torch.cat([ref_tensor, ref_tensor], dim=1)
                alt_input = torch.cat([ref_tensor, alt_tensor], dim=1)
                
                with torch.no_grad():
                    ref_pred, _ = model(ref_input)
                    alt_pred, _ = model(alt_input)
                    ves = abs(ref_pred.item() - alt_pred.item())
                    alt_maf = max(0.0, alt_pred.item())
                    
                is_driver = (gene_info is not None)
                gene_name = gene_info["name"] if gene_info else (clinvar_rec["gene_symbol"] if clinvar_rec else "-")
                
                if clinvar_rec:
                    classification = f"ClinVar: {clinvar_rec['clinical_significance']}"
                    description = f"Liên kết bệnh lý: {clinvar_rec['phenotype_list']}"
                    is_pathogenic = "pathogenic" in clinvar_rec['clinical_significance'].lower()
                    is_vus = "uncertain" in clinvar_rec['clinical_significance'].lower()
                else:
                    classification, severity, rarity, description, _ = get_clinical_interpretation(ves, alt_maf, is_driver=is_driver)
                    is_pathogenic = classification.startswith("Có khả năng gây bệnh")
                    is_vus = classification.startswith("Chưa rõ ý nghĩa lâm sàng")
                    
                if is_pathogenic:
                    pathogenic_count += 1
                elif is_vus:
                    vus_count += 1
                    
                if is_driver:
                    prs_score += ves
                    driver_hits += 1
                    
                results.append({
                    "gene": gene_name,
                    "chrom": f"chr{chrom}",
                    "pos": pos,
                    "mutation": f"{ref} > {alt}",
                    "ves": ves,
                    "maf": alt_maf,
                    "classification": classification,
                    "description": description,
                    "is_driver": is_driver
                })
            except Exception as e:
                pass
                
        return {
            "variants": results,
            "prs_score": prs_score,
            "driver_hits": driver_hits,
            "pathogenic_count": pathogenic_count,
            "vus_count": vus_count,
            "conclusion": "High Risk" if prs_score >= 0.3 or pathogenic_count > 0 else ("Moderate Risk" if prs_score >= 0.1 or vus_count > 0 else "Low Risk")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/simulate-offspring")
def simulate_offspring_endpoint(req: OffspringSimRequest):
    father_path = base_dir / "data" / req.father_vcf
    if not father_path.exists():
        father_path = base_dir / req.father_vcf
    mother_path = base_dir / "data" / req.mother_vcf
    if not mother_path.exists():
        mother_path = base_dir / req.mother_vcf
        
    if not father_path.exists() or not mother_path.exists():
        raise HTTPException(status_code=400, detail="Không tìm thấy tệp VCF của Bố hoặc Mẹ.")
        
    try:
        fasta = get_fasta()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load Model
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
        
        father_vars = parse_vcf_genotype_app(father_path)
        mother_vars = parse_vcf_genotype_app(mother_path)
        
        # Merge
        all_keys = set()
        father_map = {}
        for v in father_vars:
            key = (v["chrom"], v["pos"], v["ref"], v["alt"])
            all_keys.add(key)
            father_map[key] = v
        mother_map = {}
        for v in mother_vars:
            key = (v["chrom"], v["pos"], v["ref"], v["alt"])
            all_keys.add(key)
            mother_map[key] = v
            
        merged_loci = []
        for key in sorted(all_keys):
            chrom, pos, ref, alt = key
            merged_loci.append({
                "chrom": chrom,
                "pos": pos,
                "ref": ref,
                "alt": alt,
                "id": father_map.get(key, {}).get("id") or mother_map.get(key, {}).get("id") or "rs_var",
                "father_gt": father_map.get(key, {}).get("gt", "0/0"),
                "mother_gt": mother_map.get(key, {}).get("gt", "0/0")
            })
            
        if not merged_loci:
            return {"message": "Không tìm thấy biến thể di truyền nào.", "embryos": []}
            
        loci_predictions = {}
        for locus in merged_loci:
            chrom = locus["chrom"]
            pos = locus["pos"]
            ref = locus["ref"]
            alt = locus["alt"]
            
            clinvar_rec = query_clinvar(chrom, pos, ref, alt)
            gene_info, gene_type = lookup_gene_all(chrom, pos)
            
            if not clinvar_rec and not gene_info:
                continue
                
            strand = "+"
            if gene_info and gene_info.get("strand", "+") == "-":
                strand = "-"
                
            try:
                end = pos + len(ref) - 1
                ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand)
                ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
                alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
                ref_input = torch.cat([ref_tensor, ref_tensor], dim=1)
                alt_input = torch.cat([ref_tensor, alt_tensor], dim=1)
                
                with torch.no_grad():
                    ref_pred, _ = model(ref_input)
                    alt_pred, _ = model(alt_input)
                    ves = abs(ref_pred.item() - alt_pred.item())
                    alt_maf = max(0.0, alt_pred.item())
                    
                if clinvar_rec:
                    gene_name = clinvar_rec["gene_symbol"]
                    if gene_type is None:
                        gene_type = "clinvar_disease"
                        if chrom == "X" and "pathogenic" in clinvar_rec["clinical_significance"].lower():
                            gene_type = "lethal_x"
                    classification = f"ClinVar: {clinvar_rec['clinical_significance']}"
                    desc = f"Bệnh liên quan: {clinvar_rec['phenotype_list']}"
                else:
                    gene_name = gene_info["name"]
                    is_driver = (gene_type == "cancer")
                    classification, severity, rarity, desc, _ = get_clinical_interpretation(ves, alt_maf, is_driver=is_driver)
                    
                loci_predictions[(chrom, pos)] = {
                    "ves": ves,
                    "alt_maf": alt_maf,
                    "classification": classification,
                    "description": desc,
                    "gene_name": gene_name,
                    "gene_type": gene_type,
                    "clinvar_rec": clinvar_rec
                }
            except Exception as e:
                continue
                
        sim_embryos = []
        death_events = []
        
        for sim_idx in range(req.num_simulations):
            is_male = random.choice([True, False])
            embryo_vars = []
            is_viable = True
            death_reason = ""
            
            for locus in merged_loci:
                chrom = locus["chrom"]
                pos = locus["pos"]
                pred = loci_predictions.get((chrom, pos))
                if not pred:
                    continue
                    
                f_gt = locus["father_gt"]
                f_alleles = [0, 0] if f_gt in ["0/0", "0"] else ([0, 1] if f_gt in ["0/1", "1/0"] else [1, 1])
                
                m_gt = locus["mother_gt"]
                m_alleles = [0, 0] if m_gt in ["0/0", "0"] else ([0, 1] if m_gt in ["0/1", "1/0"] else [1, 1])
                
                if chrom == "X":
                    if is_male:
                        offspring_gt = f"{random.choice(m_alleles)}"
                    else:
                        offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"
                else:
                    offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"
                    
                if offspring_gt in ["0/0", "0"]:
                    continue
                    
                # Check X-linked lethality
                if chrom == "X" and is_male and offspring_gt == "1":
                    if pred["gene_type"] == "lethal_x":
                        is_lethal = False
                        if pred["clinvar_rec"] and "pathogenic" in pred["clinvar_rec"]["clinical_significance"].lower():
                            is_lethal = True
                        elif pred["ves"] >= 0.0005:
                            is_lethal = True
                            
                        if is_lethal:
                            is_viable = False
                            death_reason = f"Đột biến nghiêm trọng liên kết X trên gen thiết yếu {pred['gene_name']} (Mô tả: {pred['description']})"
                            
                embryo_vars.append({
                    "chrom": chrom,
                    "pos": pos,
                    "gene": pred["gene_name"],
                    "gene_type": pred["gene_type"],
                    "gt": offspring_gt,
                    "ves": pred["ves"],
                    "maf": pred["alt_maf"],
                    "classification": pred["classification"],
                    "description": pred["description"]
                })
                
            sim_embryos.append({
                "id": sim_idx + 1,
                "sex": "Nam" if is_male else "Nữ",
                "is_viable": is_viable,
                "death_reason": death_reason,
                "variants": embryo_vars
            })
            if not is_viable:
                death_events.append(death_reason)
                
        # Calculate statistics
        viable_embryos = [e for e in sim_embryos if e["is_viable"]]
        total_viable = len(viable_embryos)
        males_viable = len([e for e in viable_embryos if e["sex"] == "Nam"])
        females_viable = len([e for e in viable_embryos if e["sex"] == "Nữ"])
        
        # Calculate Cancer PRS per gene
        gene_ves_sums = {g["name"]: [] for g in CANCER_GENES}
        for embryo in viable_embryos:
            embryo_gene_ves = {g["name"]: 0.0 for g in CANCER_GENES}
            for var in embryo["variants"]:
                if var["gene_type"] == "cancer":
                    embryo_gene_ves[var["gene"]] += var["ves"]
            for g_name, v_val in embryo_gene_ves.items():
                gene_ves_sums[g_name].append(v_val)
                
        avg_gene_ves = {k: np.mean(v) if v else 0.0 for k, v in gene_ves_sums.items()}
        total_avg_prs = sum(avg_gene_ves.values())
        
        # PGx Genotype
        pgx_results = []
        for g in PHARMACOGENOMICS_GENES:
            g_name = g["name"]
            g_drugs = ", ".join(g["drugs"])
            
            g_ves_vals = []
            for embryo in viable_embryos:
                embryo_g_ves = sum(var["ves"] for var in embryo["variants"] if var["gene"] == g_name)
                g_ves_vals.append(embryo_g_ves)
            avg_g_ves = np.mean(g_ves_vals) if g_ves_vals else 0.0
            
            if avg_g_ves < 0.0005:
                phenotype = "Normal Metabolizer"
                recommendation = "Liều dùng thông thường theo hướng dẫn lâm sàng tiêu chuẩn."
            else:
                phenotype = "Poor Metabolizer"
                if g_name == "CYP2D6":
                    recommendation = "Tránh dùng Codeine/Tramadol (nguy cơ ngộ độc hoặc không có tác dụng). Cân nhắc dùng NSAIDs hoặc Morphine thay thế."
                elif g_name == "CYP2C19":
                    recommendation = "Hiệu quả clopidogrel (Plavix) giảm đáng kể, tăng nguy cơ huyết khối. Khuyến nghị dùng Prasugrel hoặc Ticagrelor."
                else: # DPYD
                    recommendation = "Chống chỉ định dùng 5-Fluorouracil, Capecitabine. Nguy cơ nhiễm độc tủy xương cực kỳ nặng."
                    
            pgx_results.append({
                "gene": g_name,
                "phenotype": phenotype,
                "drugs": g_drugs,
                "recommendation": recommendation
            })
            
        # ClinVar general diseases
        risk_summary = {}
        for embryo in viable_embryos:
            is_male = (embryo["sex"] == "Nam")
            for var in embryo["variants"]:
                gene = var["gene"]
                gt = var["gt"]
                chrom = var["chrom"]
                
                pred = loci_predictions.get((chrom, var["pos"]))
                if not pred or not pred.get("clinvar_rec"):
                    continue
                    
                clinvar = pred["clinvar_rec"]
                disease_name = clinvar["phenotype_list"]
                
                if disease_name not in risk_summary:
                    risk_summary[disease_name] = {
                        "gene": gene,
                        "chrom": chrom,
                        "total": 0,
                        "affected": 0,
                        "carrier": 0,
                        "inheritance": "Recessive" if chrom != "X" else "X-linked"
                    }
                    if gene in ["TP53", "BRCA1", "BRCA2", "PTEN", "APC"]:
                        risk_summary[disease_name]["inheritance"] = "Dominant"
                        
                risk_summary[disease_name]["total"] += 1
                inheritance = risk_summary[disease_name]["inheritance"]
                
                if inheritance == "Dominant":
                    if gt in ["1/1", "0/1", "1/0", "1"]:
                        risk_summary[disease_name]["affected"] += 1
                elif inheritance == "X-linked":
                    if is_male:
                        if gt == "1":
                            risk_summary[disease_name]["affected"] += 1
                    else:
                        if gt in ["0/1", "1/0"]:
                            risk_summary[disease_name]["carrier"] += 1
                        elif gt == "1/1":
                            risk_summary[disease_name]["affected"] += 1
                else: # Recessive
                    if gt == "1/1":
                        risk_summary[disease_name]["affected"] += 1
                    elif gt in ["0/1", "1/0"]:
                        risk_summary[disease_name]["carrier"] += 1
                        
        report_rows = []
        for disease, stats in risk_summary.items():
            pct_affected = (stats["affected"] / total_viable) * 100
            pct_carrier = (stats["carrier"] / total_viable) * 100
            report_rows.append({
                "disease": disease,
                "gene": stats["gene"],
                "inheritance": stats["inheritance"],
                "pct_affected": pct_affected,
                "pct_carrier": pct_carrier if stats["inheritance"] != "Dominant" else 0.0
            })
            
        return {
            "total_simulations": req.num_simulations,
            "total_viable": total_viable,
            "males_viable": males_viable,
            "females_viable": females_viable,
            "death_events": death_events,
            "avg_prs_score": total_avg_prs,
            "avg_gene_prs": avg_gene_ves,
            "pgx_results": pgx_results,
            "clinvar_diseases": report_rows
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
