#!/usr/bin/env python
"""
OncoVariant v2.0 — Stratified Training & Zero-Leakage Evaluation Pipeline
for Siamese Nucleotide Transformer v2-50M + LoRA.

Data Split Discipline (Zero Chromosome / Sequence Leakage):
- Train: Chromosomes 1..20 excluding 8 & 9 (stratified balanced sampling across all 18 chromosomes)
- Validation: Chromosomes 8 & 9 (independent model selection & early stopping)
- Test: Chromosomes 21 & 22 (strictly held-out final clinical benchmark)

Hardware Optimized for RTX 3050 4GB VRAM:
- FP16 Automatic Mixed Precision (AMP)
- Batch size 16 + Gradient Accumulation 2 (effective batch size 32)
- LoRA rank r=8 (<1% trainable parameters)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import sys
import json
import math
import time
import random
import sqlite3
import logging
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pyfaidx import Fasta
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)

sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import genomics_utils as utils
from nt_model import OncoVariantNTModel, get_nt_tokenizer, DEFAULT_MODEL_ID


def setup_logger(logs_dir: Path):
    logs_dir.mkdir(exist_ok=True)
    log_file = logs_dir / "train_nt_classifier.log"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)


def load_all_splits_clinvar(
    clinvar_db_path: Path,
    fasta_path: Path,
    train_chroms: List[str],
    val_chroms: List[str],
    test_chroms: List[str],
    train_per_class: int,
    val_per_class: int,
    test_per_class: int,
    window_size: int = 510,
    seed: int = 42,
):
    """
    Single-pass streaming scan over clinvar.db with per-chromosome reservoir sampling.
    Avoids 40+ full SQLite table scans (~2-3s total instead of minutes!) while guaranteeing
    deduplicated, chromosome-stratified, zero-leakage Train / Val / Test splits.
    """
    rng = random.Random(seed)
    fasta = Fasta(str(fasta_path))
    conn = sqlite3.connect(str(clinvar_db_path))
    cursor = conn.cursor()

    split_of = {}
    quota_of = {}
    for c in train_chroms:
        split_of[c] = "train"
        quota_of[c] = max(1, math.ceil(train_per_class / len(train_chroms)) * 2)
    for c in val_chroms:
        split_of[c] = "val"
        quota_of[c] = max(1, math.ceil(val_per_class / len(val_chroms)) * 2)
    for c in test_chroms:
        split_of[c] = "test"
        quota_of[c] = max(1, math.ceil(test_per_class / len(test_chroms)) * 2)

    # Reservoir buffers: reservoirs[(chrom, label)] = list of (pos, ref, alt)
    reservoirs: Dict[Tuple[str, int], List[Tuple[int, str, str]]] = {}
    seen_counts: Dict[Tuple[str, int], int] = {}
    seen_keys = set()

    cursor.execute(
        "SELECT chrom, pos, ref, alt, clinical_significance FROM clinvar "
        "WHERE length(ref) <= 20 AND length(alt) <= 20 AND ref != alt"
    )
    for chrom, pos, ref, alt, sig in cursor:
        if chrom not in split_of or not sig:
            continue
        if "Conflicting" in sig or "conflicting" in sig:
            continue
        sig_l = sig.lower()
        is_path = "pathogenic" in sig_l
        is_ben = "benign" in sig_l
        if is_path == is_ben:  # skip ambiguous or neither
            continue
        label = 1 if is_path else 0

        dedup_key = (chrom, pos, ref, alt)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        rk = (chrom, label)
        cap = quota_of[chrom]
        cnt = seen_counts.get(rk, 0) + 1
        seen_counts[rk] = cnt

        buf = reservoirs.setdefault(rk, [])
        if len(buf) < cap:
            buf.append((int(pos), ref, alt))
        else:
            j = rng.randint(0, cnt - 1)
            if j < cap:
                buf[j] = (int(pos), ref, alt)

    conn.close()

    def build_split(chroms: List[str], target_per_class: int):
        per_c = max(1, math.ceil(target_per_class / len(chroms)))
        p_list, b_list = [], []
        for c in chroms:
            p_cand = reservoirs.get((c, 1), [])
            b_cand = reservoirs.get((c, 0), [])
            rng.shuffle(p_cand)
            rng.shuffle(b_cand)

            p_added = 0
            for pos, ref, alt in p_cand:
                if p_added >= per_c:
                    break
                ref_seq, alt_seq = utils.get_fixed_window_sequences(
                    fasta, c, pos, ref, alt, strand="+", window_size=window_size
                )
                if ref_seq and alt_seq and "NNNNN" not in ref_seq:
                    p_list.append((ref_seq, alt_seq, 1.0, 1.0 if len(ref) != len(alt) else 0.0))
                    p_added += 1

            b_added = 0
            for pos, ref, alt in b_cand:
                if b_added >= p_added:
                    break
                ref_seq, alt_seq = utils.get_fixed_window_sequences(
                    fasta, c, pos, ref, alt, strand="+", window_size=window_size
                )
                if ref_seq and alt_seq and "NNNNN" not in ref_seq:
                    b_list.append((ref_seq, alt_seq, 0.0, 1.0 if len(ref) != len(alt) else 0.0))
                    b_added += 1

        rng.shuffle(p_list)
        rng.shuffle(b_list)
        n = min(target_per_class, len(p_list), len(b_list))
        samples = p_list[:n] + b_list[:n]
        rng.shuffle(samples)
        indel_cnt = sum(1 for s in samples if s[3] > 0.5)
        logging.info(
            f"Chroms {chroms}: Loaded {n:,} Pathogenic + {n:,} Benign = {len(samples):,} samples "
            f"(Indels: {indel_cnt:,} / {100.0 * indel_cnt / max(1, len(samples)):.1f}%)"
        )
        return samples

    return (
        build_split(train_chroms, train_per_class),
        build_split(val_chroms, val_per_class),
        build_split(test_chroms, test_per_class),
    )


class SiameseVariantDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, str, float, float]], use_augmentation: bool = False):
        self.samples = samples
        self.use_augmentation = use_augmentation

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ref_seq, alt_seq, label, is_indel = self.samples[idx]
        if self.use_augmentation and random.random() < 0.5:
            ref_seq = utils.reverse_complement(ref_seq)
            alt_seq = utils.reverse_complement(alt_seq)
        return ref_seq, alt_seq, label, is_indel


def make_collate_fn(tokenizer, max_length: int = 128):
    def collate(batch):
        ref_seqs = [b[0] for b in batch]
        alt_seqs = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.float32).unsqueeze(-1)
        is_indels = torch.tensor([b[3] for b in batch], dtype=torch.float32)

        ref_enc = tokenizer(
            ref_seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        )
        alt_enc = tokenizer(
            alt_seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        )
        return {
            "ref_input_ids": ref_enc["input_ids"],
            "ref_attention_mask": ref_enc["attention_mask"],
            "alt_input_ids": alt_enc["input_ids"],
            "alt_attention_mask": alt_enc["attention_mask"],
            "labels": labels,
            "is_indel": is_indels,
        }

    return collate


@torch.no_grad()
def evaluate(model: OncoVariantNTModel, loader: DataLoader, device: torch.device, use_amp: bool) -> Dict[str, float]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    steps = 0
    all_probs = []
    all_targets = []
    all_indels = []

    for batch in loader:
        ref_ids = batch["ref_input_ids"].to(device, non_blocking=True)
        ref_mask = batch["ref_attention_mask"].to(device, non_blocking=True)
        alt_ids = batch["alt_input_ids"].to(device, non_blocking=True)
        alt_mask = batch["alt_attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        is_indel = batch["is_indel"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(ref_ids, ref_mask, alt_ids, alt_mask, is_indel=is_indel)
            loss = criterion(out["logits"], labels)

        probs = torch.sigmoid(out["logits"].float()).cpu().numpy().reshape(-1)
        all_probs.append(probs)
        all_targets.append(labels.cpu().numpy().reshape(-1))
        all_indels.append(is_indel.cpu().numpy().reshape(-1))
        total_loss += loss.item()
        steps += 1

    probs_arr = np.concatenate(all_probs)
    targets_arr = np.concatenate(all_targets)
    indels_arr = np.concatenate(all_indels)
    preds_bin = (probs_arr >= 0.5).astype(int)

    auc = float(roc_auc_score(targets_arr, probs_arr))
    auprc = float(average_precision_score(targets_arr, probs_arr))
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets_arr, preds_bin, average="binary", zero_division=0
    )
    tn = np.sum((targets_arr == 0) & (preds_bin == 0))
    fp = np.sum((targets_arr == 0) & (preds_bin == 1))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Strict SNP-only subset metrics (proves genuine sequence learning beyond Indel signal)
    snp_mask = indels_arr < 0.5
    snp_auc = 0.0
    snp_auprc = 0.0
    snp_count = int(np.sum(snp_mask))
    if snp_count > 10 and len(np.unique(targets_arr[snp_mask])) == 2:
        snp_auc = float(roc_auc_score(targets_arr[snp_mask], probs_arr[snp_mask]))
        snp_auprc = float(average_precision_score(targets_arr[snp_mask], probs_arr[snp_mask]))

    return {
        "loss": float(total_loss / max(1, steps)),
        "auc_roc": auc,
        "auprc": auprc,
        "snp_only_auc_roc": snp_auc,
        "snp_only_auprc": snp_auprc,
        "snp_only_count": snp_count,
        "f1": float(f1),
        "precision": float(precision),
        "sensitivity": float(recall),
        "specificity": specificity,
        "num_samples": int(len(targets_arr)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train OncoVariant v2.0 NT-v2-50M + LoRA Pathogenicity Classifier")
    parser.add_argument("--train_per_class", type=int, default=12000, help="Pathogenic & Benign samples each for training")
    parser.add_argument("--val_per_class", type=int, default=1500, help="Samples per class for Chr 8-9 validation")
    parser.add_argument("--test_per_class", type=int, default=1500, help="Samples per class for Chr 21-22 held-out test")
    parser.add_argument("--window_size", type=int, default=510, help="Centered DNA window length (multiple of 6)")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Micro-batch size (fits 4GB VRAM)")
    parser.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config = cfg_loader.load_config("configs/config.yaml")
    base_dir = Path(config.paths.base_dir)
    clinvar_db_path = base_dir / "data" / "clinvar.db"
    fasta_path = base_dir / config.paths.fasta_file
    models_dir = base_dir / config.paths.models_dir
    reports_dir = base_dir / config.paths.reports_dir
    logs_dir = base_dir / config.paths.logs_dir
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    setup_logger(logs_dir)
    logging.info("=" * 70)
    logging.info("ONCOVARIANT v2.0 — NT-v2-50M + LoRA SIAMESE CLASSIFIER TRAINING")
    logging.info("=" * 70)
    logging.info(
        f"Config: window={args.window_size}bp | train={args.train_per_class*2:,} | "
        f"val={args.val_per_class*2:,} | test={args.test_per_class*2:,} | "
        f"epochs={args.epochs} | bs={args.batch_size}x{args.grad_accum} | lr={args.lr} | lora_r={args.lora_r}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logging.info(f"Device: {device} | AMP FP16: {use_amp}")

    # Strict Chromosome-level Split (Zero Leakage)
    train_chroms = [str(c) for c in range(1, 21) if c not in (8, 9)]
    val_chroms = ["8", "9"]
    test_chroms = ["21", "22"]

    t_data = time.time()
    train_samples, val_samples, test_samples = load_all_splits_clinvar(
        clinvar_db_path=clinvar_db_path,
        fasta_path=fasta_path,
        train_chroms=train_chroms,
        val_chroms=val_chroms,
        test_chroms=test_chroms,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        test_per_class=args.test_per_class,
        window_size=args.window_size,
        seed=args.seed,
    )
    logging.info(f"Data assembly completed in {time.time() - t_data:.1f}s")

    tokenizer = get_nt_tokenizer(DEFAULT_MODEL_ID)
    collate_fn = make_collate_fn(tokenizer, max_length=(args.window_size // 6) + 8)

    train_loader = DataLoader(
        SiameseVariantDataset(train_samples, use_augmentation=True),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        SiameseVariantDataset(val_samples, use_augmentation=False),
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        SiameseVariantDataset(test_samples, use_augmentation=False),
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = OncoVariantNTModel(
        model_id=DEFAULT_MODEL_ID,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.1,
        head_dropout=0.25,
        window_size=args.window_size,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    logging.info(
        f"Parameters: {n_trainable:,} trainable / {total_params:,} total ({100.0 * n_trainable / total_params:.2f}%)"
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    total_opt_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(10, int(0.1 * total_opt_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_path = models_dir / "best_nt_classifier.pth"
    best_val_auc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]", leave=False)
        for step_idx, batch in enumerate(pbar, start=1):
            ref_ids = batch["ref_input_ids"].to(device, non_blocking=True)
            ref_mask = batch["ref_attention_mask"].to(device, non_blocking=True)
            alt_ids = batch["alt_input_ids"].to(device, non_blocking=True)
            alt_mask = batch["alt_attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            is_indel = batch["is_indel"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(ref_ids, ref_mask, alt_ids, alt_mask, is_indel=is_indel)
                loss = criterion(out["logits"], labels) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum
            steps += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step_idx % 100 == 0:
                pbar.set_postfix(loss=f"{running_loss / steps:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running_loss / max(1, steps)
        val_metrics = evaluate(model, val_loader, device, use_amp)
        ep_time = time.time() - t_ep
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if use_amp else 0.0

        logging.info(
            f"Epoch {epoch}/{args.epochs} ({ep_time:.1f}s | VRAM {peak_vram:.2f}GB) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val AUC-ROC: {val_metrics['auc_roc']:.4f} (SNP-only: {val_metrics['snp_only_auc_roc']:.4f}) | "
            f"Val AUPRC: {val_metrics['auprc']:.4f} | Val F1: {val_metrics['f1']:.4f}"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["auc_roc"] > best_val_auc:
            best_val_auc = val_metrics["auc_roc"]
            model.save_checkpoint(
                checkpoint_path,
                metadata={
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "train_samples": len(train_samples),
                    "window_size": args.window_size,
                },
            )
            logging.info(f"  -> New best Val AUC-ROC: {best_val_auc:.4f}! Saved to {checkpoint_path}")

    # Final strictly unseen Test Evaluation on Chromosomes 21 & 22
    logging.info("=" * 70)
    logging.info("FINAL STRICTLY HELD-OUT TEST BENCHMARK (CHROMOSOMES 21 & 22)")
    logging.info("=" * 70)
    best_model, meta = OncoVariantNTModel.load_checkpoint(checkpoint_path, device)
    test_metrics = evaluate(best_model, test_loader, device, use_amp)
    logging.info(
        f"Test Samples (Chr 21 & 22): {test_metrics['num_samples']:,} (SNP-only: {test_metrics['snp_only_count']:,})\n"
        f"  Overall AUC-ROC:  {test_metrics['auc_roc']:.4f} | AUPRC: {test_metrics['auprc']:.4f}\n"
        f"  SNP-Only AUC-ROC: {test_metrics['snp_only_auc_roc']:.4f} | AUPRC: {test_metrics['snp_only_auprc']:.4f}\n"
        f"  F1-Score:         {test_metrics['f1']:.4f}\n"
        f"  Precision:        {test_metrics['precision']:.4f}\n"
        f"  Sensitivity:      {test_metrics['sensitivity']:.4f}\n"
        f"  Specificity:      {test_metrics['specificity']:.4f}"
    )

    # Save benchmark report JSON
    report = {
        "model": DEFAULT_MODEL_ID,
        "architecture": "Siamese NT-v2-50M + LoRA (r=8) + Evolutionary LLR + Differential Fusion",
        "window_size_bp": args.window_size,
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
        "history": history,
    }
    report_path = reports_dir / "nt_benchmark.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logging.info(f"Saved benchmark report to: {report_path}")


if __name__ == "__main__":
    main()
