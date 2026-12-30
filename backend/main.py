import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import sys
import json
import math
import time
import random
import sqlite3
import subprocess
import threading
from pathlib import Path
from typing import Optional, List
import numpy as np
import pandas as pd
import psutil
from pyfaidx import Fasta
from Bio.Seq import Seq

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add code folder to path to reuse core modules
sys.path.append(str(Path(__file__).resolve().parent.parent / "code"))

import config as cfg_loader
import dataset as ds_loader
import genomics_utils as utils
import generate_report_plots as report_plots
import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

parse_vcf = utils.parse_vcf
lookup_cancer_gene = utils.lookup_cancer_gene
get_clinical_interpretation = utils.get_clinical_interpretation
PHARMACOGENOMICS_GENES = utils.PHARMACOGENOMICS_GENES
CANCER_GENES = utils.CANCER_GENES
LETHAL_X_GENES = utils.LETHAL_X_GENES
lookup_gene_all = utils.lookup_gene

# Setup FastAPI App
app = FastAPI(title="OncoVariant Clinical Genomics API", version="2.0.0")

# Restrict CORS to development frontend ports
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load biological configurations
config = cfg_loader.load_config()
base_dir = Path(config.paths.base_dir)
fasta_path = base_dir / config.paths.fasta_file
checkpoint_path = base_dir / config.paths.models_dir / "best_model.pth"
classifier_path = base_dir / config.paths.models_dir / "best_classifier.pth"
nt_classifier_path = base_dir / config.paths.models_dir / "best_nt_classifier.pth"
nt_benchmark_path = base_dir / config.paths.reports_dir / "nt_benchmark.json"

# Lazy caches for FASTA and Deep Learning models
_fasta = None
_nt_cache = {"model": None, "tokenizer": None, "meta": {}, "mtime": 0.0}
_telemetry_cache = {"ts": 0.0, "data": None}


def get_fasta():
    global _fasta
    if _fasta is None:
        if not fasta_path.exists():
            raise FileNotFoundError(f"FASTA reference genome not found at {fasta_path}")
        _fasta = Fasta(str(fasta_path))
    return _fasta


def load_nt_classifier(device):
    """Lazy-load and cache OncoVariant v2.0 Siamese NT-v2-50M + LoRA model."""
    global _nt_cache
    if not nt_classifier_path.exists():
        return None, None, {}
    mtime = nt_classifier_path.stat().st_mtime
    if _nt_cache["model"] is not None and _nt_cache["mtime"] == mtime:
        return _nt_cache["model"], _nt_cache["tokenizer"], _nt_cache["meta"]
    try:
        import nt_model as nt_mod
        model, meta = nt_mod.OncoVariantNTModel.load_checkpoint(nt_classifier_path, device)
        tokenizer = nt_mod.get_nt_tokenizer(model.model_id)
        _nt_cache = {"model": model, "tokenizer": tokenizer, "meta": meta, "mtime": mtime}
        return model, tokenizer, meta
    except Exception as e:
        print(f"[Warning] Could not load NT-v2-50M classifier: {e}")
        return None, None, {}

def load_models(device):
    """Load both MAF regression model and ClinVar Pathogenicity Classifier."""
    model_reg = None
    if checkpoint_path.exists():
        try:
            m = DNAModel(
                seq_len=config.model.seq_len,
                num_classes=config.model.num_classes,
                conv_channels=config.model.conv_channels,
                conv_kernel=config.model.conv_kernel,
                lstm_hidden=config.model.lstm_hidden,
                dropout=config.model.dropout,
                scale_output=2.0
            ).to(device)
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
            m.load_state_dict(ckpt['model_state_dict'])
            m.eval()
            model_reg = m
        except Exception as e:
            print(f"[Warning] Could not load regression model: {e}")

    model_cls = None
    if classifier_path.exists():
        try:
            m = DNAModel(
                seq_len=config.model.seq_len,
                num_classes=1,
                conv_channels=config.model.conv_channels,
                conv_kernel=config.model.conv_kernel,
                lstm_hidden=config.model.lstm_hidden,
                dropout=config.model.dropout,
                in_channels=8,
                scale_output=1.0
            ).to(device)
            ckpt = torch.load(classifier_path, map_location=device, weights_only=True)
            m.load_state_dict(ckpt['model_state_dict'])
            m.eval()
            model_cls = m
        except Exception as e:
            print(f"[Warning] Could not load classifier model: {e}")

    return model_reg, model_cls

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
    model_mode: str = "nt_lora"  # "nt_lora" (OncoVariant v2.0) or "cnn_bilstm" (Legacy MAF baseline)
    epochs: int = 3
    batch_size: int = 16
    max_train_samples: int = 4000
    max_val_samples: int = 1000
    learning_rate: float = 0.0003
    pearson_weight: float = 0.5
    weight_decay: float = 0.01
    dropout: float = 0.25
    lora_r: int = 8
    window_size: int = 510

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

# Global Training State & Thread Lock (prevents duplicate concurrent GPU training runs)
_train_lock = threading.Lock()
training_state = {
    "is_training": False,
    "stop_requested": False,
    "model_mode": "nt_lora",
    "current_epoch": 0,
    "total_epochs": 0,
    "current_batch": 0,
    "total_batches": 0,
    "progress_pct": 0.0,
    "history": [],
    "logs": [],
    "scatter_data": [],
    "roc_data": [],
    "test_metrics": None,
    "batch_metrics": [],
    "error": None
}


def _append_train_log(msg: str):
    training_state["logs"].append(msg)
    if len(training_state["logs"]) > 80:
        training_state["logs"].pop(0)


def run_nt_training_thread(req: TrainRequest):
    """Live background training loop for OncoVariant v2.0 Siamese NT-v2-50M + LoRA."""
    global training_state, _nt_cache
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, roc_curve
        import nt_model as nt_mod
        import train_nt_classifier as nt_train

        training_state["is_training"] = True
        training_state["stop_requested"] = False
        training_state["model_mode"] = "nt_lora"
        training_state["current_epoch"] = 0
        training_state["total_epochs"] = req.epochs
        training_state["current_batch"] = 0
        training_state["total_batches"] = 0
        training_state["progress_pct"] = 0.0
        training_state["history"] = []
        training_state["logs"] = []
        training_state["scatter_data"] = []
        training_state["roc_data"] = []
        training_state["test_metrics"] = None
        training_state["batch_metrics"] = []
        training_state["error"] = None

        clinvar_db_path = base_dir / "data" / "clinvar.db"
        models_dir = base_dir / config.paths.models_dir
        reports_dir = base_dir / config.paths.reports_dir
        models_dir.mkdir(exist_ok=True)
        reports_dir.mkdir(exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        train_per_class = max(50, req.max_train_samples // 2)
        val_per_class = max(50, req.max_val_samples // 2)
        test_per_class = min(1000, val_per_class)
        window_size = max(120, (int(req.window_size) // 6) * 6)
        batch_size = max(4, min(32, int(req.batch_size)))
        grad_accum = 2 if batch_size <= 16 else 1

        _append_train_log(f"Khởi chạy OncoVariant v2.0 (NT-v2-50M + LoRA r={req.lora_r}) trên {device}...")
        _append_train_log(
            f"Cấu hình: window={window_size}bp | train={train_per_class*2:,} | val={val_per_class*2:,} | "
            f"epochs={req.epochs} | bs={batch_size}x{grad_accum} | lr={req.learning_rate} | wd={req.weight_decay}"
        )
        _append_train_log("Đang quét ClinVar SQLite phân tầng chống rò rỉ NST (Train: Chr 1-20 | Val: Chr 8-9 | Test: Chr 21-22)...")
        time.sleep(0.01)

        train_chroms = [str(c) for c in range(1, 21) if c not in (8, 9)]
        val_chroms = ["8", "9"]
        test_chroms = ["21", "22"]

        train_samples, val_samples, test_samples = nt_train.load_all_splits_clinvar(
            clinvar_db_path=clinvar_db_path,
            fasta_path=fasta_path,
            train_chroms=train_chroms,
            val_chroms=val_chroms,
            test_chroms=test_chroms,
            train_per_class=train_per_class,
            val_per_class=val_per_class,
            test_per_class=test_per_class,
            window_size=window_size,
            seed=42,
        )
        _append_train_log(
            f"Đã nạp xong dữ liệu: Train={len(train_samples):,} | Val={len(val_samples):,} | Test={len(test_samples):,} mẫu."
        )
        time.sleep(0.01)

        if training_state["stop_requested"]:
            _append_train_log("Đã dừng huấn luyện theo yêu cầu người dùng.")
            return

        tokenizer = nt_mod.get_nt_tokenizer(nt_mod.DEFAULT_MODEL_ID)
        collate_fn = nt_train.make_collate_fn(tokenizer, max_length=(window_size // 6) + 8)

        train_loader = DataLoader(
            nt_train.SiameseVariantDataset(train_samples, use_augmentation=True),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
        )
        val_loader = DataLoader(
            nt_train.SiameseVariantDataset(val_samples, use_augmentation=False),
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )
        test_loader = DataLoader(
            nt_train.SiameseVariantDataset(test_samples, use_augmentation=False),
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )

        _append_train_log("Đang nạp pretrained backbone Nucleotide Transformer v2-50M + gắn LoRA adapter...")
        model = nt_mod.OncoVariantNTModel(
            model_id=nt_mod.DEFAULT_MODEL_ID,
            lora_r=req.lora_r,
            lora_alpha=req.lora_r * 2,
            lora_dropout=0.1,
            head_dropout=req.dropout,
            window_size=window_size,
        ).to(device)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        total_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in trainable_params)
        _append_train_log(
            f"Sẵn sàng: {n_trainable:,} / {total_params:,} tham số huấn luyện ({100.0 * n_trainable / total_params:.2f}%)."
        )

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(trainable_params, lr=req.learning_rate, weight_decay=req.weight_decay)
        total_batches_per_epoch = len(train_loader)
        training_state["total_batches"] = total_batches_per_epoch
        total_opt_steps = max(1, math.ceil(total_batches_per_epoch / grad_accum) * req.epochs)
        warmup_steps = max(5, int(0.1 * total_opt_steps))

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_auc = 0.0
        total_steps_all = max(1, total_batches_per_epoch * req.epochs)
        done_steps_all = 0

        for epoch in range(1, req.epochs + 1):
            if training_state["stop_requested"]:
                break
            training_state["current_epoch"] = epoch
            model.train()
            running_loss = 0.0
            steps = 0
            optimizer.zero_grad()

            for step_idx, batch in enumerate(train_loader, start=1):
                if training_state["stop_requested"]:
                    _append_train_log("Đang dừng huấn luyện an toàn theo yêu cầu...")
                    break
                t0 = time.time()
                ref_ids = batch["ref_input_ids"].to(device)
                ref_mask = batch["ref_attention_mask"].to(device)
                alt_ids = batch["alt_input_ids"].to(device)
                alt_mask = batch["alt_attention_mask"].to(device)
                labels = batch["labels"].to(device)
                is_indel = batch["is_indel"].to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(ref_ids, ref_mask, alt_ids, alt_mask, is_indel=is_indel)
                    loss = criterion(out["logits"], labels) / grad_accum

                scaler.scale(loss).backward()
                raw_loss = float(loss.item() * grad_accum)
                running_loss += raw_loss
                steps += 1
                done_steps_all += 1

                # Compute instant batch accuracy for live chart movement during Epoch 1
                with torch.no_grad():
                    b_preds = (torch.sigmoid(out["logits"].float()) >= 0.5).float()
                    batch_acc = float((b_preds == labels).float().mean().item())

                if step_idx % grad_accum == 0 or step_idx == total_batches_per_epoch:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

                elapsed = max(0.001, time.time() - t0)
                batch_speed = len(labels) / elapsed
                training_state["current_batch"] = step_idx
                training_state["progress_pct"] = round(min(99.0, 100.0 * done_steps_all / total_steps_all), 1)
                training_state["batch_metrics"].append({
                    "step": int(done_steps_all),
                    "loss": round(raw_loss, 4),
                    "speed": float(batch_speed),
                    "acc": round(batch_acc, 4),
                })
                if len(training_state["batch_metrics"]) > 100:
                    training_state["batch_metrics"].pop(0)

                if step_idx == 1 or step_idx % 10 == 0 or step_idx == total_batches_per_epoch:
                    vram_gb = (torch.cuda.memory_allocated() / (1024 ** 3)) if use_amp else 0.0
                    _append_train_log(
                        f"Epoch {epoch}/{req.epochs} [Train] - Batch {step_idx}/{total_batches_per_epoch} | "
                        f"Loss: {raw_loss:.4f} | Acc: {batch_acc*100:.1f}% | {batch_speed:.1f} mẫu/giây | VRAM: {vram_gb:.2f}GB"
                    )

                # Live mid-epoch ROC preview (first 160 val samples) so ROC chart animates early in Epoch 1
                if epoch == 1 and step_idx % 40 == 0 and step_idx < total_batches_per_epoch:
                    model.eval()
                    p_probs, p_targs = [], []
                    with torch.no_grad():
                        for v_i, vb in enumerate(val_loader):
                            if v_i >= 5:
                                break
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                vo = model(
                                    vb["ref_input_ids"].to(device),
                                    vb["ref_attention_mask"].to(device),
                                    vb["alt_input_ids"].to(device),
                                    vb["alt_attention_mask"].to(device),
                                    is_indel=vb["is_indel"].to(device),
                                )
                            p_probs.append(torch.sigmoid(vo["logits"].float()).cpu().numpy().reshape(-1))
                            p_targs.append(vb["labels"].numpy().reshape(-1))
                    if p_probs:
                        pp = np.concatenate(p_probs)
                        pt = np.concatenate(p_targs)
                        if len(np.unique(pt)) == 2:
                            pfpr, ptpr, _ = roc_curve(pt, pp)
                            pidx = np.linspace(0, len(pfpr) - 1, min(40, len(pfpr))).astype(int)
                            training_state["roc_data"] = [
                                {"fpr": round(float(pfpr[i]), 4), "tpr": round(float(ptpr[i]), 4)} for i in pidx
                            ]
                            p_auc = float(roc_auc_score(pt, pp))
                            _append_train_log(f"  [Live Preview @ Batch {step_idx}] Quick Val AUC (Chr 8-9): {p_auc:.4f}")
                    model.train()

                # Yield GIL so FastAPI polling & telemetry stay instantaneous
                time.sleep(0.005)

            if training_state["stop_requested"]:
                break

            train_loss = running_loss / max(1, steps)
            _append_train_log(f"Epoch {epoch}/{req.epochs} [Validation] - Đang đánh giá trên NST độc lập Chr 8 & 9...")
            time.sleep(0.005)

            # Evaluate with ROC points
            model.eval()
            val_loss_sum = 0.0
            val_steps = 0
            all_probs, all_targets, all_indels = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    ref_ids = batch["ref_input_ids"].to(device)
                    ref_mask = batch["ref_attention_mask"].to(device)
                    alt_ids = batch["alt_input_ids"].to(device)
                    alt_mask = batch["alt_attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    is_indel = batch["is_indel"].to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(ref_ids, ref_mask, alt_ids, alt_mask, is_indel=is_indel)
                        v_loss = criterion(out["logits"], labels)
                    val_loss_sum += v_loss.item()
                    val_steps += 1
                    all_probs.append(torch.sigmoid(out["logits"].float()).cpu().numpy().reshape(-1))
                    all_targets.append(labels.cpu().numpy().reshape(-1))
                    all_indels.append(is_indel.cpu().numpy().reshape(-1))
                    time.sleep(0.002)

            probs_arr = np.concatenate(all_probs)
            targets_arr = np.concatenate(all_targets)
            indels_arr = np.concatenate(all_indels)
            preds_bin = (probs_arr >= 0.5).astype(int)

            val_loss = float(val_loss_sum / max(1, val_steps))
            val_auc = float(roc_auc_score(targets_arr, probs_arr))
            val_auprc = float(average_precision_score(targets_arr, probs_arr))
            _, val_rec, val_f1, _ = precision_recall_fscore_support(
                targets_arr, preds_bin, average="binary", zero_division=0
            )
            snp_mask = indels_arr < 0.5
            snp_auc = float(roc_auc_score(targets_arr[snp_mask], probs_arr[snp_mask])) if (
                np.sum(snp_mask) > 10 and len(np.unique(targets_arr[snp_mask])) == 2
            ) else 0.0

            # Build 45-point ROC curve for Recharts
            fpr, tpr, _ = roc_curve(targets_arr, probs_arr)
            idxs = np.linspace(0, len(fpr) - 1, min(45, len(fpr))).astype(int)
            training_state["roc_data"] = [
                {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idxs
            ]

            training_state["history"].append({
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "auc_roc": float(val_auc),
                "snp_only_auc_roc": float(snp_auc),
                "auprc": float(val_auprc),
                "f1": float(val_f1),
            })

            _append_train_log(
                f"Epoch {epoch}/{req.epochs} Xong | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val AUC: {val_auc:.4f} (SNP-only: {snp_auc:.4f}) | F1: {val_f1:.4f}"
            )

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                model.save_checkpoint(
                    nt_classifier_path,
                    metadata={
                        "epoch": epoch,
                        "val_auc": val_auc,
                        "val_snp_auc": snp_auc,
                        "train_samples": len(train_samples),
                        "window_size": window_size,
                    },
                )
                _append_train_log(f"  -> Đạt kỷ lục Val AUC {best_val_auc:.4f}! Đã lưu {nt_classifier_path.name}")

        # Final Held-Out Test Evaluation on Chr 21 & 22
        if not training_state["stop_requested"] and nt_classifier_path.exists():
            _append_train_log("Đang kiểm định cuối cùng trên tập Test giữ kín Chr 21 & 22 (Zero Data Leakage)...")
            best_model, _ = nt_mod.OncoVariantNTModel.load_checkpoint(nt_classifier_path, device)
            test_metrics = nt_train.evaluate(best_model, test_loader, device, use_amp)
            training_state["test_metrics"] = test_metrics
            training_state["progress_pct"] = 100.0

            report = {
                "model": nt_mod.DEFAULT_MODEL_ID,
                "architecture": f"Siamese NT-v2-50M + LoRA (r={req.lora_r}) + Evolutionary LLR + Differential Fusion",
                "window_size_bp": window_size,
                "split": {
                    "train_chroms": train_chroms,
                    "val_chroms": val_chroms,
                    "test_chroms": test_chroms,
                    "train_samples": len(train_samples),
                    "val_samples": len(val_samples),
                    "test_samples": len(test_samples),
                },
                "best_val_auc": best_val_auc,
                "test_metrics_chr21_22": test_metrics,
                "baseline_cnn_bilstm_test_auc": 0.6058,
                "history": training_state["history"],
            }
            with open(nt_benchmark_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

            # Auto-generate high-resolution 300 DPI PNG benchmark chart
            try:
                report_plots.generate_benchmark_figure()
            except Exception as plot_err:
                print(f"[Warning] Could not generate PNG benchmark plot: {plot_err}")

            # Invalidate cache so Tab 2 immediately uses the new checkpoint
            _nt_cache = {"model": None, "tokenizer": None, "meta": {}, "mtime": 0.0}

            _append_train_log(
                f"HOÀN TẤT! Test Chr 21-22 -> Overall AUC: {test_metrics['auc_roc']:.4f} | "
                f"SNP-Only AUC: {test_metrics['snp_only_auc_roc']:.4f} | AUPRC: {test_metrics['auprc']:.4f} | "
                f"F1: {test_metrics['f1']:.4f}"
            )
        elif training_state["stop_requested"]:
            _append_train_log("Tiến trình huấn luyện đã dừng theo yêu cầu.")
    except Exception as e:
        training_state["error"] = str(e)
        _append_train_log(f"ERROR: {str(e)}")
    finally:
        training_state["is_training"] = False
        training_state["stop_requested"] = False


def run_training_thread(req: TrainRequest):
    if getattr(req, "model_mode", "nt_lora") == "nt_lora":
        run_nt_training_thread(req)
        return

    global training_state
    try:
        from scipy.stats import pearsonr, spearmanr
        
        training_state["is_training"] = True
        training_state["stop_requested"] = False
        training_state["model_mode"] = "cnn_bilstm"
        training_state["current_epoch"] = 0
        training_state["total_epochs"] = req.epochs
        training_state["current_batch"] = 0
        training_state["total_batches"] = 0
        training_state["progress_pct"] = 0.0
        training_state["history"] = []
        training_state["logs"] = []
        training_state["scatter_data"] = []
        training_state["roc_data"] = []
        training_state["test_metrics"] = None
        training_state["batch_metrics"] = []
        training_state["error"] = None
        
        parquet_path = base_dir / getattr(config.paths, "dataset_parquet", "processed/dataset.parquet")
        sequences_path = base_dir / config.paths.sequences_csv
        variants_path = base_dir / config.paths.filtered_variants_csv
        models_dir = base_dir / config.paths.models_dir
        models_dir.mkdir(exist_ok=True)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        training_state["logs"].append(f"Loading datasets on device: {device}...")
        train_dataset = ds_loader.DNAStreamingDataset(
            parquet_path=parquet_path,
            sequences_path=sequences_path,
            variants_path=variants_path,
            mode="train",
            max_samples=req.max_train_samples,
            use_augmentation=config.training.use_augmentation
        )
        val_dataset = ds_loader.DNAStreamingDataset(
            parquet_path=parquet_path,
            sequences_path=sequences_path,
            variants_path=variants_path,
            mode="val",
            max_samples=req.max_val_samples,
            use_augmentation=False
        )
        
        train_loader = DataLoader(train_dataset, batch_size=req.batch_size, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=req.batch_size, num_workers=0)
        
        dropout = getattr(req, "dropout", config.model.dropout)
        lr = getattr(req, "learning_rate", config.training.learning_rate)
        weight_decay = getattr(req, "weight_decay", config.training.weight_decay)
        pearson_weight = getattr(req, "pearson_weight", 0.5)

        training_state["logs"].append(
            f"Hyperparameters: LR={lr} | WeightDecay={weight_decay} | Dropout={dropout} | PearsonLossWeight={pearson_weight}"
        )

        model = DNAModel(
            seq_len=config.model.seq_len,
            num_classes=config.model.num_classes,
            conv_channels=config.model.conv_channels,
            conv_kernel=config.model.conv_kernel,
            lstm_hidden=config.model.lstm_hidden,
            dropout=dropout,
            scale_output=2.0
        ).to(device)
        
        criterion = nn.HuberLoss(delta=1.0)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        
        use_amp = config.training.use_amp and (device.type == "cuda")
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        
        best_loss = float('inf')
        
        total_train_batches = math.ceil(req.max_train_samples / req.batch_size) if req.max_train_samples > 0 else 40
        training_state["total_batches"] = total_train_batches
        for epoch in range(1, req.epochs + 1):
            if training_state["stop_requested"]:
                _append_train_log("Đã dừng huấn luyện theo yêu cầu.")
                break
            training_state["current_epoch"] = epoch
            
            # Train
            model.train()
            train_loss = 0.0
            train_steps = 0
            for batch_x, batch_y in train_loader:
                if training_state["stop_requested"]:
                    break
                t0 = time.time()
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs, _ = model(batch_x)
                    huber = criterion(outputs, batch_y)
                    p_loss = pearson_correlation_loss(outputs, batch_y)
                    loss = huber + pearson_weight * p_loss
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
                training_state["current_batch"] = train_steps
                training_state["progress_pct"] = round(
                    min(100.0, 100.0 * ((epoch - 1) * total_train_batches + train_steps) / max(1, req.epochs * total_train_batches)),
                    1,
                )

                if train_steps % 5 == 0 or train_steps == 1:
                    training_state["logs"].append(
                        f"Epoch {epoch}/{req.epochs} [Train] - Batch {train_steps}/{total_train_batches} | Loss: {loss.item():.4f} | {batch_speed:.1f} mẫu/giây"
                    )
                    if len(training_state["logs"]) > 50:
                        training_state["logs"].pop(0)

                # Cooperative sleep to yield GIL to FastAPI HTTP event loop
                time.sleep(0.005)

            epoch_train_loss = float(train_loss / max(1, train_steps))
            
            # Val
            training_state["logs"].append(f"Epoch {epoch}/{req.epochs} [Validation] - Đang kiểm tra tập độc lập...")
            if len(training_state["logs"]) > 50:
                training_state["logs"].pop(0)
            time.sleep(0.005)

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
                        loss = huber + pearson_weight * p_loss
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

            training_state["logs"].append(
                f"Epoch {epoch}/{req.epochs} Hoàn thành | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Pearson r: {val_pearson:.4f}"
            )
            if len(training_state["logs"]) > 50:
                training_state["logs"].pop(0)
            
        training_state["logs"].append("Huấn luyện hoàn tất! Trọng số mô hình tối ưu đã được lưu thành công.")
        if len(training_state["logs"]) > 50:
            training_state["logs"].pop(0)

        # Update in-memory model_reg with newly trained weights
        global model_reg
        model_reg = model
        model_reg.eval()
    except Exception as e:
        training_state["error"] = str(e)
        training_state["logs"].append(f"ERROR: {str(e)}")
    finally:
        training_state["is_training"] = False

# API routes
@app.get("/api/status")
def get_status():
    fasta_exists = fasta_path.exists()
    weights_exists = checkpoint_path.exists() or nt_classifier_path.exists()
    clinvar_exists = (base_dir / "data" / "clinvar.db").exists()
    nt_exists = nt_classifier_path.exists()
    nt_benchmark = None
    if nt_benchmark_path.exists():
        try:
            with open(nt_benchmark_path, "r", encoding="utf-8") as f:
                nt_benchmark = json.load(f)
        except Exception:
            nt_benchmark = None
    return {
        "fasta_exists": fasta_exists,
        "weights_exists": weights_exists,
        "nt_model_exists": nt_exists,
        "active_engine": "NT-v2-50M + LoRA (Siamese 510bp)" if nt_exists else "CNN-BiLSTM-Attention (101bp)",
        "clinvar_exists": clinvar_exists,
        "fasta_path": str(fasta_path),
        "weights_path": str(nt_classifier_path if nt_exists else checkpoint_path),
        "nt_benchmark": nt_benchmark,
    }


@app.get("/api/telemetry")
def get_hardware_telemetry():
    """Return genuine real-time CPU, RAM, and CUDA/NVIDIA GPU hardware telemetry."""
    now = time.time()
    if _telemetry_cache["data"] is not None and (now - _telemetry_cache["ts"]) < 1.8:
        return _telemetry_cache["data"]

    cpu_pct = round(psutil.cpu_percent(interval=None), 1)
    vm = psutil.virtual_memory()
    ram_used_gb = round(vm.used / (1024 ** 3), 2)
    ram_total_gb = round(vm.total / (1024 ** 3), 2)
    cpu_threads = psutil.cpu_count(logical=True) or 1

    gpu_name = "CPU Only"
    gpu_temp = None
    gpu_util = None
    vram_used_gb = 0.0
    vram_total_gb = 0.0
    cuda_available = torch.cuda.is_available()

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_total_gb = round(props.total_memory / (1024 ** 3), 2)
        vram_used_gb = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1.5,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    gpu_temp = int(float(parts[0]))
                    gpu_util = int(float(parts[1]))
                    vram_used_gb = round(float(parts[2]) / 1024.0, 2)
                    vram_total_gb = round(float(parts[3]) / 1024.0, 2)
        except Exception:
            pass

    data = {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_temp_c": gpu_temp,
        "gpu_util_pct": gpu_util,
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "cpu_pct": cpu_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "cpu_threads": cpu_threads,
    }
    _telemetry_cache["ts"] = now
    _telemetry_cache["data"] = data
    return data

@app.get("/api/list-vcfs")
def list_vcfs():
    vcf_dir = base_dir / "data"
    vcfs = list(vcf_dir.glob("*.vcf")) + list(base_dir.glob("*.vcf"))
    return [str(p.name) for p in vcfs]

@app.post("/api/train")
def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    with _train_lock:
        if training_state["is_training"]:
            raise HTTPException(status_code=400, detail="Mô hình đang được huấn luyện!")
        # Lock synchronously BEFORE scheduling background task to prevent double-launch race conditions
        training_state["is_training"] = True
        training_state["stop_requested"] = False
        training_state["model_mode"] = req.model_mode
        training_state["current_epoch"] = 0
        training_state["total_epochs"] = req.epochs
        training_state["current_batch"] = 0
        training_state["total_batches"] = 0
        training_state["progress_pct"] = 0.0
        training_state["history"] = []
        training_state["logs"] = [f"Đã tiếp nhận yêu cầu huấn luyện ({req.model_mode})..."]
        training_state["scatter_data"] = []
        training_state["roc_data"] = []
        training_state["test_metrics"] = None
        training_state["batch_metrics"] = []
        training_state["error"] = None
    background_tasks.add_task(run_training_thread, req)
    return {"message": f"Bắt đầu huấn luyện mô hình ({req.model_mode})...", "status": "started"}

@app.post("/api/train/stop")
def stop_training():
    if not training_state["is_training"]:
        return {"message": "Không có tiến trình huấn luyện nào đang chạy.", "status": "idle"}
    training_state["stop_requested"] = True
    return {"message": "Đã gửi tín hiệu dừng huấn luyện an toàn...", "status": "stopping"}

@app.get("/api/train/status")
def get_train_status():
    return training_state

@app.get("/api/train/report-image")
def download_benchmark_report_image():
    """Generate (if needed) and return the 300 DPI OncoVariant v2.0 benchmark PNG."""
    png_path = base_dir / config.paths.reports_dir / "oncovariant_v2_benchmark.png"
    if nt_benchmark_path.exists():
        try:
            report_plots.generate_benchmark_figure()
        except Exception as e:
            print(f"[Warning] Plot refresh failed: {e}")
    if not png_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Chưa có dữ liệu benchmark để xuất ảnh. Hãy chạy huấn luyện NT-v2-50M trước!"
        )
    return FileResponse(
        path=str(png_path),
        media_type="image/png",
        filename="OncoVariant_v2_Benchmark_300DPI.png",
    )

@app.post("/api/analyze-patient")
async def analyze_patient_endpoint(
    selected_vcf: Optional[str] = Form(None),
    uploaded_vcf: Optional[UploadFile] = File(None),
    pathogenicity_threshold: float = Form(70.0)
):
    target_vcf_path = None
    if uploaded_vcf:
        safe_filename = Path(uploaded_vcf.filename).name
        if not safe_filename.lower().endswith(".vcf"):
            safe_filename += ".vcf"
        temp_dir = base_dir / "data" / "temp"
        temp_dir.mkdir(exist_ok=True, parents=True)
        target_vcf_path = temp_dir / safe_filename
        with open(target_vcf_path, "wb") as f:
            f.write(await uploaded_vcf.read())
    elif selected_vcf:
        safe_name = Path(selected_vcf).name
        candidate = base_dir / "data" / safe_name
        if not candidate.exists():
            candidate = base_dir / safe_name
        if candidate.exists() and candidate.resolve().is_relative_to(base_dir.resolve()):
            target_vcf_path = candidate
            
    if target_vcf_path is None or not target_vcf_path.exists():
        raise HTTPException(status_code=400, detail="Vui lòng tải lên hoặc chọn file VCF hợp lệ!")
        
    try:
        variants = parse_vcf(target_vcf_path)
        if not variants:
            return {"message": "File VCF không chứa bất kỳ biến thể hợp lệ nào.", "variants": []}
            
        fasta = get_fasta()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load Models (Primary: NT-v2-50M + LoRA, Secondary/Legacy: MAF Regression + CNN Classifier)
        nt_model, nt_tokenizer, nt_meta = load_nt_classifier(device)
        model_reg, model_cls = load_models(device)
        if nt_model is None and model_reg is None and model_cls is None:
            raise HTTPException(
                status_code=400,
                detail="Chưa tìm thấy mô hình checkpoint. Vui lòng chạy huấn luyện ít nhất 1 Epoch trước khi phân tích!"
            )

        # Open a single reusable SQLite connection for ClinVar lookups
        clinvar_db_path = base_dir / "data" / "clinvar.db"
        clinvar_conn = sqlite3.connect(str(clinvar_db_path)) if clinvar_db_path.exists() else None
        clinvar_cur = clinvar_conn.cursor() if clinvar_conn else None

        results = []
        prs_score = 0.0
        driver_hits = 0
        pathogenic_count = 0
        vus_count = 0

        try:
            for var in variants:
                chrom = var["chrom"]
                pos = var["pos"]
                ref = var["ref"]
                alt = var["alt"]

                clinvar_rec = None
                if clinvar_cur is not None:
                    try:
                        chrom_clean = str(chrom).upper().replace("CHR", "")
                        clinvar_cur.execute(
                            "SELECT gene_symbol, clinical_significance, phenotype_list FROM clinvar "
                            "WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
                            (chrom_clean, pos, ref.upper(), alt.upper()),
                        )
                        row = clinvar_cur.fetchone()
                        if row:
                            clinvar_rec = {
                                "gene_symbol": row[0],
                                "clinical_significance": row[1],
                                "phenotype_list": row[2],
                            }
                    except Exception:
                        pass

                gene_info = lookup_cancer_gene(chrom, pos)

                if not clinvar_rec and not gene_info:
                    continue

                strand = "+"
                if gene_info and gene_info.get("strand", "+") == "-":
                    strand = "-"

                try:
                    # Indel-safe fixed-window 101bp sequences for legacy MAF regression / fallback
                    ref_seq_101, alt_seq_101 = utils.get_fixed_window_sequences(
                        fasta, chrom, pos, ref, alt, strand=strand, window_size=101
                    )
                    if not ref_seq_101 or not alt_seq_101:
                        continue

                    ref_tensor = ds_loader.one_hot_encode(ref_seq_101).unsqueeze(0).to(device)
                    alt_tensor = ds_loader.one_hot_encode(alt_seq_101).unsqueeze(0).to(device)
                    ref_input = torch.cat([ref_tensor, ref_tensor], dim=1)
                    alt_input = torch.cat([ref_tensor, alt_tensor], dim=1)

                    ves = 0.0
                    alt_maf = 0.001
                    pathogenicity_prob = None
                    semantic_shift = None
                    llr_shift = None
                    xai_profile = []
                    engine_used = "CNN-BiLSTM-Attention"

                    with torch.no_grad():
                        if model_reg:
                            ref_pred, _ = model_reg(ref_input)
                            alt_pred, _ = model_reg(alt_input)
                            ves = abs(ref_pred.item() - alt_pred.item())
                            raw_pred = alt_pred.item()
                            alt_maf = max(0.0, (math.exp(min(2.0, raw_pred)) - 1.0) / 10.0)

                        # Primary Engine: OncoVariant v2.0 Siamese NT-v2-50M + LoRA + Real XAI Attention
                        if nt_model is not None and nt_tokenizer is not None:
                            win_sz = getattr(nt_model, "window_size", 510)
                            ref_510, alt_510 = utils.get_fixed_window_sequences(
                                fasta, chrom, pos, ref, alt, strand=strand, window_size=win_sz
                            )
                            if ref_510 and alt_510:
                                max_tok = (win_sz // 6) + 8
                                ref_enc = nt_tokenizer(
                                    [ref_510], return_tensors="pt", padding=True, truncation=True, max_length=max_tok
                                )
                                alt_enc = nt_tokenizer(
                                    [alt_510], return_tensors="pt", padding=True, truncation=True, max_length=max_tok
                                )
                                is_indel_t = torch.tensor([1.0 if len(ref) != len(alt) else 0.0], device=device)
                                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                    nt_out = nt_model(
                                        ref_enc["input_ids"].to(device),
                                        ref_enc["attention_mask"].to(device),
                                        alt_enc["input_ids"].to(device),
                                        alt_enc["attention_mask"].to(device),
                                        is_indel=is_indel_t,
                                        output_attentions=True,
                                    )
                                prob = float(torch.sigmoid(nt_out["logits"].float()).item())
                                pathogenicity_prob = round(prob * 100.0, 1)
                                semantic_shift = round(float(nt_out["semantic_shift"].item()), 5)
                                llr_shift = round(float(nt_out["llr_shift"].item()), 4)
                                engine_used = "NT-v2-50M + LoRA"

                                # Build compact XAI Attention Hotspot profile centered on mutation (offset in bp)
                                if "xai_attention" in nt_out:
                                    attn_vec = nt_out["xai_attention"][0].cpu().numpy().tolist()
                                    delta_vec = nt_out["xai_delta"][0].cpu().numpy().tolist()
                                    n_bins = len(attn_vec)
                                    center_bin = n_bins // 2
                                    # Take 25 6-mer bins around mutation (-72bp .. 0bp .. +72bp) for crisp visualization
                                    b_start = max(0, center_bin - 12)
                                    b_end = min(n_bins, center_bin + 13)
                                    for b_idx in range(b_start, b_end):
                                        rel_bp = (b_idx - center_bin) * 6
                                        seq_slice = alt_510[b_idx * 6 : (b_idx + 1) * 6]
                                        ref_slice = ref_510[b_idx * 6 : (b_idx + 1) * 6]
                                        xai_profile.append({
                                            "offset_bp": rel_bp,
                                            "label": "MUT" if rel_bp == 0 else (f"+{rel_bp}" if rel_bp > 0 else str(rel_bp)),
                                            "kmer": seq_slice,
                                            "ref_kmer": ref_slice,
                                            "attention": round(float(attn_vec[b_idx]), 4),
                                            "delta": round(float(delta_vec[b_idx]), 4),
                                            "is_center": (rel_bp == 0),
                                        })
                        elif model_cls:
                            out_cls, _ = model_cls(alt_input)
                            pathogenicity_prob = round(float(out_cls.item()) * 100, 1)

                    is_driver = (gene_info is not None)
                    gene_name = gene_info["name"] if gene_info else (clinvar_rec["gene_symbol"] if clinvar_rec else "-")

                    clean_phenos = []
                    if clinvar_rec:
                        classification = f"ClinVar: {clinvar_rec['clinical_significance']}"
                        clean_phenos = utils.clean_and_parse_phenotypes(clinvar_rec['phenotype_list'])
                        primary_text = " • ".join(clean_phenos[:3])
                        if len(clean_phenos) > 3:
                            primary_text += f" (+{len(clean_phenos)-3} bệnh lý khác)"
                        description = f"Liên kết bệnh lý: {primary_text}"
                        is_pathogenic = "pathogenic" in clinvar_rec['clinical_significance'].lower()
                        is_vus = "uncertain" in clinvar_rec['clinical_significance'].lower()
                        if pathogenicity_prob is not None:
                            description += f" [{engine_used} dự đoán xác suất gây bệnh: {pathogenicity_prob}%]"
                    else:
                        if pathogenicity_prob is not None:
                            vus_threshold = max(30.0, pathogenicity_threshold - 25.0)
                            if pathogenicity_prob >= pathogenicity_threshold:
                                classification = f"AI Nguy cơ cao ({pathogenicity_prob}%)"
                                is_pathogenic = True
                                is_vus = False
                                description = f"{engine_used} nhận diện biến thể trên gen {gene_name} có xác suất gây bệnh cao ({pathogenicity_prob}% >= ngưỡng {pathogenicity_threshold}%). Khuyến nghị đối chiếu lâm sàng."
                            elif pathogenicity_prob >= vus_threshold:
                                classification = f"AI Chưa rõ ý nghĩa ({pathogenicity_prob}%)"
                                is_pathogenic = False
                                is_vus = True
                                description = f"Biến thể hiếm trên gen {gene_name} với xác suất gây bệnh trung bình ({pathogenicity_prob}%). Cần theo dõi thêm."
                            else:
                                classification = f"AI Lành tính ({pathogenicity_prob}%)"
                                is_pathogenic = False
                                is_vus = False
                                description = f"Biến thể có xác suất gây bệnh thấp ({pathogenicity_prob}%), đặc trưng đa hình lành tính."
                        else:
                            classification, severity, rarity, description = get_clinical_interpretation(ves, alt_maf, is_driver=is_driver)
                            is_pathogenic = classification.startswith("Có khả năng gây bệnh")
                            is_vus = classification.startswith("Chưa rõ ý nghĩa lâm sàng")

                    if is_pathogenic:
                        pathogenic_count += 1
                    elif is_vus:
                        vus_count += 1

                    is_benign_clinvar = bool(
                        clinvar_rec
                        and "benign" in clinvar_rec["clinical_significance"].lower()
                        and "pathogenic" not in clinvar_rec["clinical_significance"].lower()
                        and "conflicting" not in clinvar_rec["clinical_significance"].lower()
                    )
                    if is_driver:
                        if not is_benign_clinvar:
                            prs_score += (semantic_shift if semantic_shift is not None else ves)
                        driver_hits += 1

                    primary_gene = gene_name.split(";")[0] if gene_name else "-"
                    gene_aliases = gene_name.split(";")[1:] if (gene_name and ";" in gene_name) else []

                    results.append({
                        "gene": primary_gene,
                        "gene_aliases": gene_aliases,
                        "chrom": f"chr{chrom}",
                        "pos": pos,
                        "mutation": f"{ref} > {alt}",
                        "pathogenicity_prob": pathogenicity_prob,
                        "semantic_shift": semantic_shift,
                        "llr_shift": llr_shift,
                        "engine_used": engine_used,
                        "xai_profile": xai_profile,
                        "ves": ves,
                        "maf": alt_maf,
                        "classification": classification,
                        "description": description,
                        "phenotypes": clean_phenos,
                        "is_driver": is_driver
                    })
                except Exception as e:
                    print(f"[Warning] Error evaluating variant {chrom}:{pos} {ref}>{alt}: {e}")
                    pass
        finally:
            if clinvar_conn is not None:
                clinvar_conn.close()
                
        return {
            "variants": results,
            "prs_score": prs_score,
            "driver_hits": driver_hits,
            "pathogenic_count": pathogenic_count,
            "vus_count": vus_count,
            "threshold_used": pathogenicity_threshold,
            "conclusion": "High Risk" if prs_score >= 0.3 or pathogenic_count > 0 else ("Moderate Risk" if prs_score >= 0.1 or vus_count > 0 else "Low Risk")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/simulate-offspring")
async def simulate_offspring_endpoint(
    father_vcf: Optional[str] = Form(None),
    mother_vcf: Optional[str] = Form(None),
    uploaded_father_vcf: Optional[UploadFile] = File(None),
    uploaded_mother_vcf: Optional[UploadFile] = File(None),
    num_simulations: int = Form(200),
):
    async def resolve_parent_vcf(selected_name: Optional[str], uploaded_file: Optional[UploadFile], role: str) -> Optional[Path]:
        if uploaded_file and uploaded_file.filename:
            safe_filename = f"{role}_{Path(uploaded_file.filename).name}"
            if not safe_filename.lower().endswith(".vcf"):
                safe_filename += ".vcf"
            temp_dir = base_dir / "data" / "temp"
            temp_dir.mkdir(exist_ok=True, parents=True)
            dest = temp_dir / safe_filename
            with open(dest, "wb") as f:
                f.write(await uploaded_file.read())
            return dest
        if selected_name:
            safe_name = Path(selected_name).name
            candidate = base_dir / "data" / safe_name
            if not candidate.exists():
                candidate = base_dir / safe_name
            if candidate.exists() and candidate.resolve().is_relative_to(base_dir.resolve()):
                return candidate
        return None

    father_path = await resolve_parent_vcf(father_vcf, uploaded_father_vcf, "father")
    mother_path = await resolve_parent_vcf(mother_vcf, uploaded_mother_vcf, "mother")

    if not father_path or not mother_path or not father_path.exists() or not mother_path.exists():
        raise HTTPException(status_code=400, detail="Vui lòng chọn hoặc tải lên tệp VCF hợp lệ cho cả Bố và Mẹ.")

    num_simulations = max(20, min(2000, int(num_simulations)))

    try:
        fasta = get_fasta()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Primary AI Engine: OncoVariant v2.0 Siamese NT-v2-50M + LoRA (falls back to legacy DNAModel if missing)
        nt_model, nt_tokenizer, _ = load_nt_classifier(device)
        legacy_model = None
        if nt_model is None and checkpoint_path.exists():
            legacy_model, _ = load_models(device)

        father_vars = parse_vcf_genotype_app(father_path)
        mother_vars = parse_vcf_genotype_app(mother_path)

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
                "mother_gt": mother_map.get(key, {}).get("gt", "0/0"),
            })

        if not merged_loci:
            return {"message": "Không tìm thấy biến thể di truyền nào.", "embryos": []}

        # Single reusable ClinVar SQLite connection
        clinvar_db_path = base_dir / "data" / "clinvar.db"
        clinvar_conn = sqlite3.connect(str(clinvar_db_path)) if clinvar_db_path.exists() else None
        clinvar_cur = clinvar_conn.cursor() if clinvar_conn else None

        loci_predictions = {}
        engine_used = "NT-v2-50M + LoRA" if nt_model is not None else "CNN-BiLSTM-Attention"
        try:
            for locus in merged_loci:
                chrom = locus["chrom"]
                pos = locus["pos"]
                ref = locus["ref"]
                alt = locus["alt"]

                clinvar_rec = None
                if clinvar_cur is not None:
                    try:
                        chrom_clean = str(chrom).upper().replace("CHR", "")
                        clinvar_cur.execute(
                            "SELECT gene_symbol, clinical_significance, phenotype_list FROM clinvar "
                            "WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
                            (chrom_clean, pos, ref.upper(), alt.upper()),
                        )
                        row = clinvar_cur.fetchone()
                        if row:
                            clinvar_rec = {
                                "gene_symbol": row[0],
                                "clinical_significance": row[1],
                                "phenotype_list": row[2],
                            }
                    except Exception:
                        pass

                gene_info, gene_type = lookup_gene_all(chrom, pos)
                if not clinvar_rec and not gene_info:
                    continue

                strand = "-" if (gene_info and gene_info.get("strand", "+") == "-") else "+"

                try:
                    ai_prob = 0.0
                    ves = 0.0
                    alt_maf = 0.001

                    with torch.no_grad():
                        if nt_model is not None and nt_tokenizer is not None:
                            win_sz = getattr(nt_model, "window_size", 510)
                            ref_510, alt_510 = utils.get_fixed_window_sequences(
                                fasta, chrom, pos, ref, alt, strand=strand, window_size=win_sz
                            )
                            if not ref_510 or not alt_510:
                                continue
                            max_tok = (win_sz // 6) + 8
                            ref_enc = nt_tokenizer([ref_510], return_tensors="pt", padding=True, truncation=True, max_length=max_tok)
                            alt_enc = nt_tokenizer([alt_510], return_tensors="pt", padding=True, truncation=True, max_length=max_tok)
                            is_indel_t = torch.tensor([1.0 if len(ref) != len(alt) else 0.0], device=device)
                            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                nt_out = nt_model(
                                    ref_enc["input_ids"].to(device),
                                    ref_enc["attention_mask"].to(device),
                                    alt_enc["input_ids"].to(device),
                                    alt_enc["attention_mask"].to(device),
                                    is_indel=is_indel_t,
                                )
                            ai_prob = float(torch.sigmoid(nt_out["logits"].float()).item())
                            ves = round(ai_prob, 4)
                        elif legacy_model is not None:
                            ref_seq, alt_seq = utils.get_fixed_window_sequences(
                                fasta, chrom, pos, ref, alt, strand=strand, window_size=101
                            )
                            if not ref_seq or not alt_seq:
                                continue
                            ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
                            alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
                            ref_pred, _ = legacy_model(torch.cat([ref_tensor, ref_tensor], dim=1))
                            alt_pred, _ = legacy_model(torch.cat([ref_tensor, alt_tensor], dim=1))
                            ves = abs(ref_pred.item() - alt_pred.item())
                            alt_maf = max(0.0, (math.exp(min(2.0, alt_pred.item())) - 1.0) / 10.0)
                            ai_prob = min(1.0, ves * 5.0)

                    # Determine clinical pathogenicity cleanly (ignore Benign ClinVar polymorphisms for disease risk!)
                    is_clinvar_benign = False
                    is_clinvar_pathogenic = False
                    if clinvar_rec:
                        sig_l = clinvar_rec["clinical_significance"].lower()
                        is_clinvar_pathogenic = ("pathogenic" in sig_l) and ("conflicting" not in sig_l)
                        is_clinvar_benign = ("benign" in sig_l) and ("pathogenic" not in sig_l) and ("conflicting" not in sig_l)
                        gene_name = gene_info["name"] if gene_info else clinvar_rec["gene_symbol"].split(";")[0]
                        if gene_type is None:
                            gene_type = "clinvar_disease"
                            if chrom == "X" and is_clinvar_pathogenic:
                                lethal_names = {g["name"] for g in LETHAL_X_GENES}
                                if gene_name in lethal_names:
                                    gene_type = "lethal_x"
                        classification = f"ClinVar: {clinvar_rec['clinical_significance']}"
                        clean_p = utils.clean_and_parse_phenotypes(clinvar_rec["phenotype_list"])
                        desc = f"Bệnh liên quan: {', '.join(clean_p[:3])}"
                    else:
                        gene_name = gene_info["name"]
                        classification = f"AI Nguy cơ cao ({ai_prob*100:.1f}%)" if ai_prob >= 0.7 else (
                            f"AI VUS ({ai_prob*100:.1f}%)" if ai_prob >= 0.45 else f"AI Lành tính ({ai_prob*100:.1f}%)"
                        )
                        desc = f"Dự đoán từ {engine_used}: xác suất gây bệnh {ai_prob*100:.1f}%"

                    # Effective cancer/PGx risk weight: 0 for confirmed Benign variants
                    effective_risk = 0.0 if is_clinvar_benign else (max(ai_prob, 0.85) if is_clinvar_pathogenic else ai_prob)

                    loci_predictions[(chrom, pos)] = {
                        "ves": effective_risk,
                        "ai_prob": ai_prob,
                        "alt_maf": alt_maf,
                        "classification": classification,
                        "description": desc,
                        "gene_name": gene_name,
                        "gene_type": gene_type,
                        "clinvar_rec": clinvar_rec,
                        "is_clinvar_benign": is_clinvar_benign,
                        "is_clinvar_pathogenic": is_clinvar_pathogenic,
                    }
                except Exception as e:
                    print(f"[Warning] Error evaluating locus {chrom}:{pos}: {e}")
                    continue
        finally:
            if clinvar_conn is not None:
                clinvar_conn.close()

        sim_embryos = []
        death_events = []

        for sim_idx in range(num_simulations):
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

                f_alleles = utils.parse_gt_alleles(locus["father_gt"])
                m_alleles = utils.parse_gt_alleles(locus["mother_gt"])

                if chrom == "X":
                    if is_male:
                        offspring_gt = f"{random.choice(m_alleles)}"
                    else:
                        offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"
                else:
                    offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"

                if offspring_gt in ["0/0", "0"]:
                    continue

                # Check X-linked lethality for male offspring on known lethal X genes
                if chrom == "X" and is_male and offspring_gt == "1":
                    if pred["gene_type"] == "lethal_x" and not pred["is_clinvar_benign"]:
                        if pred["is_clinvar_pathogenic"] or pred["ai_prob"] >= 0.75:
                            is_viable = False
                            death_reason = f"Đột biến nghiêm trọng liên kết X trên gen thiết yếu {pred['gene_name']} ({pred['description']})"

                embryo_vars.append({
                    "chrom": chrom,
                    "pos": pos,
                    "gene": pred["gene_name"],
                    "gene_type": pred["gene_type"],
                    "gt": offspring_gt,
                    "ves": pred["ves"],
                    "ai_prob": pred["ai_prob"],
                    "maf": pred["alt_maf"],
                    "classification": pred["classification"],
                    "description": pred["description"],
                })

            sim_embryos.append({
                "id": sim_idx + 1,
                "sex": "Nam" if is_male else "Nữ",
                "is_viable": is_viable,
                "death_reason": death_reason,
                "variants": embryo_vars,
            })
            if not is_viable:
                death_events.append(death_reason)

        viable_embryos = [e for e in sim_embryos if e["is_viable"]]
        total_viable = len(viable_embryos)
        males_viable = len([e for e in viable_embryos if e["sex"] == "Nam"])
        females_viable = len([e for e in viable_embryos if e["sex"] == "Nữ"])

        # Cancer Risk Burden per gene (powered by NT-v2-50M + LoRA pathogenicity probability)
        gene_ves_sums = {g["name"]: [] for g in CANCER_GENES}
        for embryo in viable_embryos:
            embryo_gene_ves = {g["name"]: 0.0 for g in CANCER_GENES}
            for var in embryo["variants"]:
                if var["gene_type"] == "cancer" and var["gene"] in embryo_gene_ves:
                    embryo_gene_ves[var["gene"]] += var["ves"]
            for g_name, v_val in embryo_gene_ves.items():
                gene_ves_sums[g_name].append(v_val)

        avg_gene_ves = {k: float(np.mean(v)) if v else 0.0 for k, v in gene_ves_sums.items()}
        total_avg_prs = float(sum(avg_gene_ves.values()))

        # All-locus inherited risk profile (covers Cancer, X-Linked, Hereditary Recessive, and PGx)
        # so Section 2 chart always visualizes real active loci even when Cancer Panel = 0.0000
        locus_stats = {}
        for embryo in sim_embryos:
            seen_genes = set()
            for var in embryo["variants"]:
                pred = loci_predictions.get((var["chrom"], var["pos"]))
                if not pred or pred.get("is_clinvar_benign"):
                    continue
                if not pred.get("is_clinvar_pathogenic") and pred.get("ai_prob", 0.0) < 0.50:
                    continue
                g_name = var["gene"].split(";")[0] if var["gene"] else "-"
                if g_name in seen_genes:
                    continue
                seen_genes.add(g_name)
                if g_name not in locus_stats:
                    g_type = var.get("gene_type") or "clinvar_disease"
                    cat_map = {
                        "cancer": "Cancer",
                        "lethal_x": "X-Linked",
                        "pgx": "Pharmacogenomics",
                        "clinvar_disease": "Hereditary",
                    }
                    locus_stats[g_name] = {
                        "gene": g_name,
                        "category": cat_map.get(g_type, "Hereditary"),
                        "carrier_or_affected_count": 0,
                        "risk_sum": 0.0,
                    }
                locus_stats[g_name]["carrier_or_affected_count"] += 1
                locus_stats[g_name]["risk_sum"] += float(var["ves"])

        all_locus_risk = []
        total_sim_denom = max(1, num_simulations)
        for g_name, st in locus_stats.items():
            all_locus_risk.append({
                "gene": g_name,
                "category": st["category"],
                "carrier_pct": round((st["carrier_or_affected_count"] / total_sim_denom) * 100.0, 1),
                "mean_ai_risk": round(st["risk_sum"] / total_sim_denom, 4),
            })
        all_locus_risk.sort(key=lambda x: x["carrier_pct"], reverse=True)

        # Pharmacogenomics (PGx) Genotype Readout
        pgx_results = []
        for g in PHARMACOGENOMICS_GENES:
            g_name = g["name"]
            g_drugs = ", ".join(g["drugs"])

            g_risk_vals = []
            for embryo in viable_embryos:
                embryo_g_risk = sum(var["ves"] for var in embryo["variants"] if var["gene"] == g_name)
                g_risk_vals.append(embryo_g_risk)
            avg_g_risk = float(np.mean(g_risk_vals)) if g_risk_vals else 0.0

            if avg_g_risk < 0.15:
                phenotype = "Normal Metabolizer"
                recommendation = "Liều dùng thông thường theo hướng dẫn lâm sàng tiêu chuẩn."
            elif avg_g_risk < 0.45:
                phenotype = "Intermediate Metabolizer"
                recommendation = f"Phát hiện biến thể giảm hoạt tính trên gen {g_name}. Khuyến nghị cân nhắc giảm liều khởi đầu và theo dõi tác dụng phụ."
            else:
                phenotype = "Poor Metabolizer"
                if g_name == "CYP2D6":
                    recommendation = "Tránh dùng Codeine/Tramadol (nguy cơ ngộ độc hoặc mất tác dụng). Cân nhắc NSAIDs hoặc Morphine thay thế."
                elif g_name == "CYP2C19":
                    recommendation = "Hiệu quả Clopidogrel (Plavix) giảm đáng kể, tăng nguy cơ huyết khối. Khuyến nghị dùng Prasugrel hoặc Ticagrelor."
                else:
                    recommendation = "Chống chỉ định dùng 5-Fluorouracil, Capecitabine. Nguy cơ nhiễm độc tủy xương cực kỳ nặng."

            pgx_results.append({
                "gene": g_name,
                "phenotype": phenotype,
                "drugs": g_drugs,
                "recommendation": recommendation,
            })

        # ClinVar Inherited Disorders (strictly exclude Benign polymorphisms so healthy parents show 0% risk!)
        risk_summary = {}
        for embryo in viable_embryos:
            is_male = (embryo["sex"] == "Nam")
            for var in embryo["variants"]:
                gene = var["gene"]
                gt = var["gt"]
                chrom = var["chrom"]

                pred = loci_predictions.get((chrom, var["pos"]))
                if not pred or not pred.get("clinvar_rec") or pred.get("is_clinvar_benign"):
                    continue
                if not pred.get("is_clinvar_pathogenic") and pred.get("ai_prob", 0.0) < 0.65:
                    continue

                clinvar = pred["clinvar_rec"]
                clean_phenos = utils.clean_and_parse_phenotypes(clinvar["phenotype_list"])
                disease_name = clean_phenos[0] if clean_phenos else clinvar["phenotype_list"]
                other_diseases = clean_phenos[1:] if len(clean_phenos) > 1 else []
                primary_gene = gene.split(";")[0] if gene else "-"

                if disease_name not in risk_summary:
                    mode = "Di truyền lặn (Recessive)" if chrom != "X" else "Liên kết NST X (X-linked)"
                    if primary_gene in ["TP53", "BRCA1", "BRCA2", "PTEN", "APC"]:
                        mode = "Di truyền trội (Dominant)"
                    risk_summary[disease_name] = {
                        "gene": primary_gene,
                        "other_diseases": other_diseases,
                        "chrom": chrom,
                        "total": 0,
                        "affected": 0,
                        "carrier": 0,
                        "inheritance": mode,
                    }

                risk_summary[disease_name]["total"] += 1
                inheritance = risk_summary[disease_name]["inheritance"]

                if "Dominant" in inheritance:
                    if gt in ["1/1", "0/1", "1/0", "1"]:
                        risk_summary[disease_name]["affected"] += 1
                elif "X-linked" in inheritance:
                    if is_male:
                        if gt == "1":
                            risk_summary[disease_name]["affected"] += 1
                    else:
                        if gt in ["0/1", "1/0"]:
                            risk_summary[disease_name]["carrier"] += 1
                        elif gt == "1/1":
                            risk_summary[disease_name]["affected"] += 1
                else:
                    if gt == "1/1":
                        risk_summary[disease_name]["affected"] += 1
                    elif gt in ["0/1", "1/0"]:
                        risk_summary[disease_name]["carrier"] += 1

        report_rows = []
        denom = max(1, total_viable)
        for disease, stats in risk_summary.items():
            pct_affected = (stats["affected"] / denom) * 100
            pct_carrier = (stats["carrier"] / denom) * 100
            report_rows.append({
                "disease": disease,
                "other_diseases": stats.get("other_diseases", []),
                "gene": stats["gene"],
                "inheritance": stats["inheritance"],
                "pct_affected": pct_affected,
                "pct_carrier": pct_carrier if "Dominant" not in stats["inheritance"] else 0.0,
            })

        return {
            "engine_used": engine_used,
            "total_simulations": num_simulations,
            "total_viable": total_viable,
            "males_viable": males_viable,
            "females_viable": females_viable,
            "death_events": death_events,
            "avg_prs_score": total_avg_prs,
            "avg_gene_prs": avg_gene_ves,
            "all_locus_risk": all_locus_risk,
            "pgx_results": pgx_results,
            "clinvar_diseases": report_rows,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
