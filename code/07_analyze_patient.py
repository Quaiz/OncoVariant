#!/usr/bin/env python
"""
Genomic Diagnostic Tool: Analyzes a patient's VCF file, checks against major cancer driver genes,
computes a Polygenic Risk Score (PRS) based on predicted Variant Effect Scores (VES),
and generates a clinical report.
"""
import os
import sys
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

CANCER_GENES = [
    {
        "name": "TP53",
        "chrom": "17",
        "start": 7668402,
        "end": 7687550,
        "description": "Gen ức chế khối u TP53 (mã hóa protein p53 - 'người gác cổng của bộ gen'). Đột biến gây mất chức năng của gen này liên quan đến Hội chứng Li-Fraumeni và làm tăng cực cao nguy cơ mắc nhiều loại ung thư khác nhau như ung thư vú, ung thư xương, và bệnh bạch cầu.",
        "cancers": ["Ung thư vú", "Ung thư xương (Osteosarcoma)", "Bệnh bạch cầu (Leukemia)", "Ung thư não", "Ung thư vỏ thượng thận"]
    },
    {
        "name": "BRCA1",
        "chrom": "17",
        "start": 43044295,
        "end": 43125483,
        "description": "Gen sửa chữa đứt gãy mạch đôi DNA BRCA1. Đột biến làm tăng đáng kể nguy cơ ung thư vú di truyền và ung thư buồng trứng ở phụ nữ (Hội chứng ung thư vú và buồng trứng di truyền - HBOC).",
        "cancers": ["Ung thư vú di truyền", "Ung thư buồng trứng", "Ung thư tuyến tiền liệt"]
    },
    {
        "name": "BRCA2",
        "chrom": "13",
        "start": 32315474,
        "end": 32400268,
        "description": "Gen tương tác với RAD51 để sửa chữa DNA BRCA2. Đột biến gen này liên quan đến tăng nguy cơ ung thư vú ở cả nam và nữ, ung thư buồng trứng, ung thư tuyến tụy và ung thư tuyến tiền liệt.",
        "cancers": ["Ung thư vú (nam & nữ)", "Ung thư buồng trứng", "Ung thư tuyến tụy", "Ung thư tuyến tiền liệt"]
    },
    {
        "name": "PTEN",
        "chrom": "10",
        "start": 87863115,
        "end": 87971930,
        "description": "Gen phosphatase ức chế con đường PI3K/AKT PTEN. Đột biến gây ra Hội chứng Cowden (đa u lành tính và tăng nguy cơ ung thư vú, tuyến giáp, nội mạc tử cung).",
        "cancers": ["Ung thư vú", "Ung thư tuyến giáp", "Ung thư nội mạc tử cung", "U não (Glioblastoma)"]
    },
    {
        "name": "EGFR",
        "chrom": "7",
        "start": 55019017,
        "end": 55211628,
        "description": "Gen mã hóa thụ thể yếu tố tăng trưởng biểu bì EGFR. Các đột biến hoạt hóa kích thích tế bào tăng sinh không kiểm soát, thường gặp trong ung thư phổi không tế bào nhỏ (NSCLC) và u nguyên bào keo.",
        "cancers": ["Ung thư phổi không tế bào nhỏ (NSCLC)", "U nguyên bào keo (Glioblastoma)"]
    },
    {
        "name": "KRAS",
        "chrom": "12",
        "start": 25205246,
        "end": 25250929,
        "description": "Gen mã hóa GTPase truyền tín hiệu KRAS. Đột biến làm protein luôn ở trạng thái hoạt động, dẫn đến phân chia tế bào liên tục, rất phổ biến trong ung thư tuyến tụy, ung thư đại trực tràng và ung thư phổi.",
        "cancers": ["Ung thư tuyến tụy", "Ung thư đại trực tràng", "Ung thư phổi không tế bào nhỏ (NSCLC)"]
    },
    {
        "name": "APC",
        "chrom": "5",
        "start": 112707431,
        "end": 112846251,
        "description": "Gen APC kiểm soát con đường Wnt/beta-catenin. Đột biến dòng mầm gây ra bệnh đa polyp tuyến gia đình (FAP), hầu như luôn dẫn đến ung thư đại trực tràng nếu không điều trị.",
        "cancers": ["Ung thư đại trực tràng", "Đa polyp tuyến gia đình (FAP)"]
    }
]

def lookup_cancer_gene(chrom: str, pos: int):
    chrom_clean = str(chrom).upper().replace("CHR", "")
    for gene in CANCER_GENES:
        if gene["chrom"] == chrom_clean and gene["start"] <= pos <= gene["end"]:
            return gene
    return None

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
    # Determine severity
    if ves < 0.02:
        severity = "Thấp (Low Impact)"
        impact_level = "low"
    elif ves < 0.10:
        severity = "Trung bình (Moderate Impact)"
        impact_level = "medium"
    else:
        severity = "Cao (High Impact)"
        impact_level = "high"
        
    # Determine rarity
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
        
    # Clinical classification logic
    if is_driver:
        if impact_level == "high" or (impact_level == "medium" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Có khả năng gây bệnh / Đột biến Driver (Likely Pathogenic - Driver Variant)"
            description = "CẢNH BÁO LÂM SÀNG: Biến thể nằm trên gen sinh ung thư quan trọng và có mức tác động biểu hiện RNA đáng kể. Có nguy cơ cao ảnh hưởng nghiêm trọng đến chức năng ức chế khối u."
        elif impact_level == "medium" or (impact_level == "low" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver)"
            description = "Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động biểu hiện RNA ở mức thấp đến trung bình. Khuyến nghị theo dõi định kỳ và kiểm tra lâm sàng bổ sung."
        else:
            classification = "Có khả năng lành tính (Likely Benign)"
            description = "Biến thể tương đối phổ biến trên gen sinh ung thư với tác động biểu hiện RNA rất thấp, ít có khả năng gây bệnh lâm sàng."
    else:
        if impact_level == "low":
            if rarity_level in ["common", "uncommon"]:
                classification = "Lành tính (Benign)"
                description = "Biến thể xuất hiện tương đối phổ biến trong quần thể với ảnh hưởng biểu hiện gen cực thấp. Đây là đa hình tự nhiên."
            else:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể hiếm gặp nhưng có tác động biểu hiện RNA rất thấp, ít có khả năng thay đổi chức năng sinh học."
        elif impact_level == "medium":
            if rarity_level in ["common", "uncommon"]:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể tương đối phổ biến có tác động biểu hiện trung bình, ít khả năng gây bệnh."
            else:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Variant of Uncertain Significance)"
                description = "Biến thể hiếm gặp có tác động biểu hiện RNA ở mức trung bình. Chưa đủ bằng chứng để phân loại là lành tính hay gây bệnh."
        else:
            if rarity_level in ["common", "uncommon"]:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Tác động cao phổ biến)"
                description = "Biến thể phổ biến nhưng mô hình ghi nhận tác động biểu hiện RNA cao. Cần thêm dữ liệu chức năng để đánh giá."
            else:
                classification = "Có khả năng gây bệnh / Nguy cơ cao (Likely Pathogenic)"
                description = "CẢNH BÁO: Biến thể hiếm gặp có điểm tác động biểu hiện RNA cực kỳ cao. Khả năng cao gây ảnh hưởng nghiêm trọng đến chức năng sinh học của gen."
                
    return classification, severity, rarity, description

def parse_vcf(vcf_path: Path):
    variants = []
    with open(vcf_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                # Fallback if space-delimited
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
            chrom = parts[0].upper().replace("CHR", "")
            pos = int(parts[1])
            vid = parts[2]
            ref = parts[3].upper()
            alt = parts[4].upper()
            
            # Simple metadata extraction if present
            info = parts[7] if len(parts) > 7 else "."
            
            variants.append({
                "chrom": chrom,
                "pos": pos,
                "id": vid,
                "ref": ref,
                "alt": alt,
                "info": info
            })
    return variants

def main():
    parser = argparse.ArgumentParser(description="Analyze patient VCF file using trained deep learning model.")
    parser.add_argument("--vcf", type=str, required=True, help="Path to input VCF file")
    parser.add_argument("--output", type=str, default=None, help="Path to output markdown report file")
    args = parser.parse_args()
    
    vcf_path = Path(args.vcf)
    if not vcf_path.exists():
        print(f"Error: VCF file not found at {vcf_path}")
        sys.exit(1)
        
    config = cfg_loader.load_config()
    
    # Check model
    checkpoint_path = Path(config.paths.base_dir) / config.paths.models_dir / "best_model.pth"
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}. Please run training first.")
        sys.exit(1)
        
    # Check FASTA reference
    fasta_path = Path(config.paths.base_dir) / config.paths.fasta_file
    if not fasta_path.exists():
        print(f"Error: FASTA genome reference not found at {fasta_path}.")
        sys.exit(1)
        
    print("Loading genome reference FASTA...")
    fasta = Fasta(str(fasta_path))
    
    print("Loading deep learning model...")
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
    
    print(f"Parsing patient VCF file: {vcf_path}...")
    variants = parse_vcf(vcf_path)
    print(f"Found {len(variants)} total variants in VCF file.")
    
    results = []
    prs_score = 0.0
    affected_genes_count = 0
    pathogenic_count = 0
    vus_count = 0
    
    print("Analyzing variants and checking target genes...")
    for idx, var in enumerate(variants, 1):
        chrom = var["chrom"]
        pos = var["pos"]
        ref = var["ref"]
        alt = var["alt"]
        
        # Check target cancer genes
        gene_info = lookup_cancer_gene(chrom, pos)
        
        # Default strand
        strand = "+"
        if gene_info and gene_info["name"] == "TP53":
            strand = "-" # TP53 is on minus strand
            
        # Extract sequences
        try:
            end = pos + len(ref) - 1
            ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand)
        except Exception as e:
            # Skip if chromosome coordinates have issues
            print(f"Warning: Skipped variant at {chrom}:{pos} due to coordinate out of range or formatting error: {e}")
            continue
            
        # Make tensor
        ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
        alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
        ref_input = torch.cat([ref_tensor, ref_tensor], dim=1)
        alt_input = torch.cat([ref_tensor, alt_tensor], dim=1)
        
        with torch.no_grad():
            ref_pred, _ = model(ref_input)
            alt_pred, _ = model(alt_input)
            
            ref_pred_val = ref_pred.item()
            alt_pred_val = alt_pred.item()
            ves = abs(ref_pred_val - alt_pred_val)
            
            ref_maf = max(0.0, ref_pred_val)
            alt_maf = max(0.0, alt_pred_val)
            
        classification, severity, rarity, description = get_clinical_interpretation(ves, alt_maf, is_driver=(gene_info is not None))
        
        is_driver = False
        gene_name = "-"
        if gene_info:
            is_driver = True
            gene_name = gene_info["name"]
            prs_score += ves  # Add to Polygenic Risk Score for driver genes
            affected_genes_count += 1
            
        if classification.startswith("Có khả năng"):
            pathogenic_count += 1
        elif classification.startswith("Chưa rõ"):
            vus_count += 1
            
        results.append({
            "chrom": chrom,
            "pos": pos,
            "id": var["id"],
            "ref": ref,
            "alt": alt,
            "gene": gene_name,
            "is_driver": is_driver,
            "ves": ves,
            "alt_maf": alt_maf,
            "classification": classification,
            "severity": severity,
            "rarity": rarity,
            "description": description
        })
        
    # Categorize patient general risk level
    if prs_score >= 0.3 or pathogenic_count > 0:
        general_risk = "Nguy cơ cao (High Risk)"
        risk_color = "red"
    elif prs_score >= 0.1 or vus_count > 0:
        general_risk = "Nguy cơ trung bình (Moderate Risk)"
        risk_color = "orange"
    else:
        general_risk = "Nguy cơ thấp (Low Risk)"
        risk_color = "green"
        
    # Write report
    if args.output:
        out_path = Path(args.output)
    else:
        reports_dir = Path(config.paths.base_dir) / "reports"
        reports_dir.mkdir(exist_ok=True)
        out_path = reports_dir / f"{vcf_path.stem}_analysis_report.md"
        
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Báo cáo Chẩn đoán Gen Bệnh nhân: {vcf_path.name}\n\n")
        f.write(f"Hệ thống đã phân tích bộ gen của bệnh nhân trên hệ tọa độ chuẩn **GRCh38** sử dụng mô hình học sâu **CNN-BiLSTM-Attention** dự báo tác động biểu hiện RNA của các biến thể đột biến.\n\n")
        
        f.write("## 1. Kết quả Chẩn đoán Tổng quan\n\n")
        f.write(f"*   **Mức độ nguy cơ tích lũy**: **{general_risk}**\n")
        f.write(f"*   **Điểm Nguy cơ Đa gen (Polygenic Risk Score - PRS)**: **{prs_score:.6f}** (Tổng VES của các đột biến thuộc gen sinh ung thư)\n")
        f.write(f"*   **Số đột biến phát hiện**: {len(variants)}\n")
        f.write(f"*   **Đột biến nằm trên Gen sinh ung thư (Oncogenes/Tumor Suppressors)**: {affected_genes_count}\n")
        f.write(f"    *   *Số biến thể có khả năng gây bệnh (Likely Pathogenic)*: **{pathogenic_count}**\n")
        f.write(f"    *   *Số biến thể chưa rõ ý nghĩa (VUS)*: **{vus_count}**\n\n")
        
        f.write("## 2. Chi tiết các Đột biến trên các Gen sinh Ung thư chính\n\n")
        f.write("| Gen | Nhiễm sắc thể | Vị trí (Position) | Đột biến | Điểm VES | Tần suất (MAF) | Phân loại Lâm sàng |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        
        driver_results = [r for r in results if r["is_driver"]]
        if not driver_results:
            f.write("| - | - | - | - | - | - | Không phát hiện đột biến nguy cơ cao nào trên các gen sinh ung chính |\n")
        else:
            for r in driver_results:
                f.write(f"| **{r['gene']}** | chr{r['chrom']} | {r['pos']} | {r['ref']} > {r['alt']} | {r['ves']:.6f} | {r['alt_maf']:.6f} | {r['classification']} |\n")
                
        f.write("\n## 3. Chi tiết Đánh giá Tác động Sinh học và Khuyến nghị\n\n")
        for r in results:
            if r["is_driver"] or r["classification"] != "Lành tính (Benign)":
                f.write(f"### Biến thể {r['id']} (chr{r['chrom']}:{r['pos']} {r['ref']} > {r['alt']})\n")
                if r["is_driver"]:
                    f.write(f"*   **Gen bị ảnh hưởng**: **{r['gene']}**\n")
                f.write(f"*   **Phân loại sinh học**: {r['classification']} (VES = {r['ves']:.6f}, MAF = {r['alt_maf']:.6f})\n")
                f.write(f"*   **Chi tiết chẩn đoán**: {r['description']}\n")
                
                # Custom warnings
                if r["classification"].startswith("Có khả năng gây bệnh"):
                    f.write("*   **Khuyến nghị lâm sàng**: Đột biến này có tác động nghiêm trọng đến biểu hiện RNA. Cần chuyển bệnh nhân đến bác sĩ chuyên khoa di truyền ung thư để làm thêm các xét nghiệm chẩn đoán sinh thiết sâu và lên phương án theo dõi sàng lọc khối u định kỳ.\n")
                elif r["classification"].startswith("Chưa rõ ý nghĩa"):
                    f.write("*   **Khuyến nghị lâm sàng**: Biến thể nằm trong vùng xám lâm sàng. Khuyến nghị theo dõi sức khỏe tổng quát và thu thập tiền sử bệnh án gia đình.\n")
                f.write("\n")
                
        f.write("\n*Báo cáo được tự động khởi tạo bởi Mô hình AI GenExpressionCancerRNA vào ngày 2026-07-05.*\n")
        
    print(f"Patient analysis complete! Report saved to: {out_path}")

if __name__ == "__main__":
    main()
