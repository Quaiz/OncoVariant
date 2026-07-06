#!/usr/bin/env python
"""
Genomic Offspring Simulation Engine:
Simulates genetic inheritance (Monte Carlo Mendel simulation) from Father and Mother VCF files,
computes offspring sex-ratio shifts due to X-linked lethal mutations,
predicts Polygenic Risk Scores (PRS) for cancers, and determines drug metabolism profiles (Pharmacogenomics).
"""
import os
import sys
import random
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pyfaidx import Fasta
from Bio.Seq import Seq
import torch

# Add current folder to path
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

# Genome Coordinates (GRCh38)
CANCER_GENES = [
    {"name": "TP53", "chrom": "17", "start": 7668402, "end": 7687550, "strand": "-"},
    {"name": "BRCA1", "chrom": "17", "start": 43044295, "end": 43125483, "strand": "+"},
    {"name": "BRCA2", "chrom": "13", "start": 32315474, "end": 32400268, "strand": "+"},
    {"name": "PTEN", "chrom": "10", "start": 87863115, "end": 87971930, "strand": "+"},
    {"name": "EGFR", "chrom": "7", "start": 55019017, "end": 55211628, "strand": "+"},
    {"name": "KRAS", "chrom": "12", "start": 25205246, "end": 25250929, "strand": "+"},
    {"name": "APC", "chrom": "5", "start": 112707431, "end": 112846251, "strand": "+"}
]

PHARMACOGENOMICS_GENES = [
    {
        "name": "CYP2D6", "chrom": "22", "start": 42126499, "end": 42130930, "strand": "+",
        "description": "Gen chuyển hóa thuốc CYP2D6. Ảnh hưởng lớn đến codeine, tamoxifen, và beta-blockers.",
        "drugs": ["Codeine", "Tamoxifen", "Tramadol", "Metoprolol"]
    },
    {
        "name": "CYP2C19", "chrom": "10", "start": 94762681, "end": 94853162, "strand": "+",
        "description": "Gen chuyển hóa thuốc CYP2C19. Quyết định hoạt tính thuốc chống đông clopidogrel (Plavix).",
        "drugs": ["Clopidogrel", "Omeprazole", "Diazepam"]
    },
    {
        "name": "DPYD", "chrom": "1", "start": 97065039, "end": 97908235, "strand": "+",
        "description": "Enzyme phân hủy thuốc hóa trị 5-Fluorouracil. Đột biến nặng gây ngộ độc cực kỳ nguy hiểm.",
        "drugs": ["5-Fluorouracil", "Capecitabine", "Tegafur"]
    }
]

LETHAL_X_GENES = [
    {
        "name": "G6PD", "chrom": "X", "start": 154531390, "end": 154552086, "strand": "+",
        "description": "Thiếu men G6PD di truyền liên kết NST X. Đột biến làm mất chức năng gen thiết yếu này ở phôi nam có thể gây tử vong sớm hoặc sảy thai tự nhiên."
    }
]

def lookup_gene(chrom: str, pos: int):
    chrom_clean = str(chrom).upper().replace("CHR", "")
    for gene in CANCER_GENES:
        if gene["chrom"] == chrom_clean and gene["start"] <= pos <= gene["end"]:
            return gene, "cancer"
    for gene in PHARMACOGENOMICS_GENES:
        if gene["chrom"] == chrom_clean and gene["start"] <= pos <= gene["end"]:
            return gene, "pharma"
    for gene in LETHAL_X_GENES:
        if gene["chrom"] == chrom_clean and gene["start"] <= pos <= gene["end"]:
            return gene, "lethal_x"
    return None, None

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

def get_clinical_interpretation(ves: float, alt_maf: float, is_driver: bool = False):
    if ves < 0.02:
        severity = "Thấp (Low Impact)"
        impact_level = "low"
    elif ves < 0.10:
        severity = "Trung bình (Moderate Impact)"
        impact_level = "medium"
    else:
        severity = "Cao (High Impact)"
        impact_level = "high"
        
    if alt_maf > 0.05:
        rarity = "Phổ biến (Common Variant)"
        rarity_level = "common"
    elif alt_maf > 0.01:
        rarity = "Ít gặp (Low Frequency)"
        rarity_level = "uncommon"
    elif alt_maf > 0.001:
        rarity = "Hiếm (Rare Variant)"
        rarity_level = "rare"
    else:
        rarity = "Cực hiếm / Novel (Ultra-rare / Novel)"
        rarity_level = "ultra-rare"
        
    if is_driver:
        if impact_level == "high" or (impact_level == "medium" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Có khả năng gây bệnh / Đột biến Driver (Likely Pathogenic - Driver Variant)"
            description = "CẢNH BÁO LÂM SÀNG: Biến thể nằm trên gen sinh ung thư quan trọng và có mức tác động biểu hiện RNA đáng kể. Có nguy cơ cao ảnh hưởng nghiêm trọng đến chức năng ức chế khối u."
        elif impact_level == "medium" or (impact_level == "low" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver)"
            description = "Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động biểu hiện RNA ở mức thấp đến trung bình."
        else:
            classification = "Có khả năng lành tính (Likely Benign)"
            description = "Biến thể tương đối phổ biến trên gen sinh ung thư với tác động biểu hiện RNA rất thấp."
    else:
        if impact_level == "low":
            if rarity_level in ["common", "uncommon"]:
                classification = "Lành tính (Benign)"
                description = "Biến thể xuất hiện tương đối phổ biến trong quần thể với ảnh hưởng biểu hiện gen cực thấp."
            else:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể hiếm gặp nhưng có tác động biểu hiện RNA rất thấp, ít có khả năng thay đổi chức năng sinh học."
        elif impact_level == "medium":
            if rarity_level in ["common", "uncommon"]:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể tương đối phổ biến có tác động biểu hiện trung bình, ít khả năng gây bệnh."
            else:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Variant of Uncertain Significance)"
                description = "Biến thể hiếm gặp có tác động biểu hiện RNA ở mức trung bình."
        else:
            if rarity_level in ["common", "uncommon"]:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Tác động cao phổ biến)"
                description = "Biến thể phổ biến nhưng mô hình ghi nhận tác động biểu hiện RNA cao."
            else:
                classification = "Có khả năng gây bệnh / Nguy cơ cao (Likely Pathogenic)"
                description = "CẢNH BÁO: Biến thể hiếm gặp có điểm tác động biểu hiện RNA cực kỳ cao."
                
    return classification, severity, rarity, description

def parse_vcf_genotype(vcf_path: Path):
    variants = []
    with open(vcf_path, "r", encoding="utf-8") as f:
        for line in f:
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
            
            # Find GT index in Format
            fmt_parts = parts[8].split(":")
            gt_idx = fmt_parts.index("GT") if "GT" in fmt_parts else 0
            
            # Extract patient genotype
            patient_parts = parts[9].split(":")
            gt = patient_parts[gt_idx] if len(patient_parts) > gt_idx else "0/0"
            
            # Clean genotype string
            gt = gt.replace("|", "/")
            
            # Skip if homozygous normal reference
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

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        
    parser = argparse.ArgumentParser(description="Simulate genetic inheritance of offspring from parents' VCFs.")
    parser.add_argument("--father", type=str, required=True, help="Path to Father VCF file")
    parser.add_argument("--mother", type=str, required=True, help="Path to Mother VCF file")
    parser.add_argument("--simulations", type=int, default=200, help="Number of Monte Carlo simulations")
    args = parser.parse_args()
    
    father_path = Path(args.father)
    mother_path = Path(args.mother)
    
    if not father_path.exists() or not mother_path.exists():
        print("Error: Input VCF file(s) not found.")
        sys.exit(1)
        
    config = cfg_loader.load_config()
    
    fasta_path = Path(config.paths.base_dir) / config.paths.fasta_file
    checkpoint_path = Path(config.paths.base_dir) / config.paths.models_dir / "best_model.pth"
    
    if not fasta_path.exists() or not checkpoint_path.exists():
        print("Error: Reference FASTA or Model checkpoint not found.")
        sys.exit(1)
        
    fasta = Fasta(str(fasta_path))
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
    
    print("Parsing parents VCF files...")
    father_vars = parse_vcf_genotype(father_path)
    mother_vars = parse_vcf_genotype(mother_path)
    
    # Merge variant locations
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
        
    # Precompute prediction values for all active variants to save computational cost
    print(f"Pre-scoring {len(merged_loci)} unique genetic loci using Deep Learning...")
    loci_predictions = {}
    for locus in merged_loci:
        chrom = locus["chrom"]
        pos = locus["pos"]
        ref = locus["ref"]
        alt = locus["alt"]
        
        gene_info, gene_type = lookup_gene(chrom, pos)
        strand = gene_info["strand"] if gene_info else "+"
        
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
                ref_val = ref_pred.item()
                alt_val = alt_pred.item()
                ves = abs(ref_val - alt_val)
                alt_maf = max(0.0, alt_val)
                
            is_driver = (gene_type == "cancer")
            classification, _, _, desc = get_clinical_interpretation(ves, alt_maf, is_driver=is_driver)
            
            loci_predictions[(chrom, pos)] = {
                "ves": ves,
                "alt_maf": alt_maf,
                "classification": classification,
                "description": desc,
                "gene_name": gene_info["name"] if gene_info else "-",
                "gene_type": gene_type
            }
        except Exception as e:
            # Skip if reference coordinate has issue
            continue
            
    print(f"Running {args.simulations} Monte Carlo Embryo Simulations...")
    sim_embryos = []
    
    for sim_idx in range(args.simulations):
        # 1. Determine sex (initial 50/50)
        is_male = random.choice([True, False])
        embryo_vars = []
        is_viable = True
        death_reason = ""
        
        # 2. Inherit alleles
        for locus in merged_loci:
            chrom = locus["chrom"]
            pos = locus["pos"]
            pred = loci_predictions.get((chrom, pos))
            if not pred:
                continue
                
            # Parse Father alleles
            f_gt = locus["father_gt"]
            if f_gt in ["0/0", "0"]:
                f_alleles = [0, 0]
            elif f_gt in ["0/1", "1/0"]:
                f_alleles = [0, 1]
            else: # 1/1
                f_alleles = [1, 1]
                
            # Parse Mother alleles
            m_gt = locus["mother_gt"]
            if m_gt in ["0/0", "0"]:
                m_alleles = [0, 0]
            elif m_gt in ["0/1", "1/0"]:
                m_alleles = [0, 1]
            else: # 1/1
                m_alleles = [1, 1]
                
            # Determine offspring allele combination
            if chrom == "X":
                if is_male:
                    # Male gets Y from father (no variant locus on X from father)
                    # and one random X allele from mother
                    inherited_allele = random.choice(m_alleles)
                    offspring_gt = f"{inherited_allele}"
                else:
                    # Female gets one random X allele from father and one from mother
                    offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"
            else:
                # Autosomal
                offspring_gt = f"{random.choice(f_alleles)}/{random.choice(m_alleles)}"
                
            # Skip if normal homozygote
            if offspring_gt in ["0/0", "0"]:
                continue
                
            # 3. Check X-linked lethal mutations in male phôi
            if chrom == "X" and is_male and offspring_gt == "1":
                if pred["gene_type"] == "lethal_x" and pred["ves"] >= 0.0005:
                    is_viable = False
                    death_reason = f"Đột biến nghiêm trọng liên kết X trên gen thiết yếu {pred['gene_name']} (VES={pred['ves']:.4f})"
                    
            embryo_vars.append({
                "chrom": chrom,
                "pos": pos,
                "gene": pred["gene_name"],
                "gene_type": pred["gene_type"],
                "gt": offspring_gt,
                "ves": pred["ves"],
                "alt_maf": pred["alt_maf"],
                "classification": pred["classification"]
            })
            
        sim_embryos.append({
            "id": sim_idx + 1,
            "sex": "Nam" if is_male else "Nữ",
            "is_viable": is_viable,
            "death_reason": death_reason,
            "variants": embryo_vars
        })
        
    # Analyze Statistics
    viable_embryos = [e for e in sim_embryos if e["is_viable"]]
    total_viable = len(viable_embryos)
    
    males_viable = len([e for e in viable_embryos if e["sex"] == "Nam"])
    females_viable = len([e for e in viable_embryos if e["sex"] == "Nữ"])
    
    print(f"\n--- KẾT QUẢ MÔ PHỎNG DI TRUYỀN PHÔI ---")
    print(f"Tổng số phôi sống sót: {total_viable}/{args.simulations}")
    print(f"Số phôi Nam sống sót: {males_viable} (Tỷ lệ: {males_viable/max(1, total_viable)*100:.1f}%)")
    print(f"Số phôi Nữ sống sót: {females_viable} (Tỷ lệ: {females_viable/max(1, total_viable)*100:.1f}%)")
    
if __name__ == "__main__":
    main()
