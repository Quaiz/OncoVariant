#!/usr/bin/env python
"""
Shared Genomic Utilities Module.
Consolidates flanking sequence extraction, clinical interpretation classification,
genotype parsing, and ClinVar querying across the codebase.
"""
from typing import Optional, Tuple, Dict, Any
from pyfaidx import Fasta
from Bio.Seq import Seq

def reverse_complement(seq: str) -> str:
    """Fast reverse complement of DNA sequence."""
    rc_map = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
    return seq.translate(rc_map)[::-1]

def get_flanking_sequences(
    fasta: Fasta, 
    chrom: str, 
    start: int, 
    end: int, 
    ref: str, 
    alt: str, 
    strand: str = "+", 
    flank_len: int = 50
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract 101bp (50bp left + ref/alt + 50bp right) context sequences around mutation.
    Returns (ref_seq, alt_seq) or (None, None) if chromosome/coordinates not found.
    """
    try:
        chrom_str = str(chrom).strip()
        chrom_key = chrom_str
        if chrom_key not in fasta:
            if chrom_key.startswith("chr"):
                chrom_key = chrom_key.replace("chr", "")
            else:
                chrom_key = f"chr{chrom_key}"
            if chrom_key not in fasta:
                return None, None

        chrom_seq = fasta[chrom_key]
        chrom_len = len(chrom_seq)

        left_start = max(1, start - flank_len)
        left_flank = str(chrom_seq[left_start - 1 : start - 1]).upper()
        if len(left_flank) < flank_len:
            left_flank = "N" * (flank_len - len(left_flank)) + left_flank

        right_end = min(chrom_len, end + flank_len)
        right_flank = str(chrom_seq[end : right_end]).upper()
        if len(right_flank) < flank_len:
            right_flank = right_flank + "N" * (flank_len - len(right_flank))

        ref_seq = left_flank + ref.upper() + right_flank
        alt_seq = left_flank + alt.upper() + right_flank

        if strand == "-":
            ref_seq = reverse_complement(ref_seq)
            alt_seq = reverse_complement(alt_seq)

        return ref_seq, alt_seq
    except Exception:
        return None, None


def get_fixed_window_sequences(
    fasta: Fasta,
    chrom: str,
    start: int,
    ref: str,
    alt: str,
    strand: str = "+",
    window_size: int = 510
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract exact fixed-length (default 510bp = 85 x 6-mer) centered Ref and Alt sequences
    around any SNP or Indel without length mismatches.
    For deletions, pulls real downstream genomic bases; for insertions, trims cleanly.
    """
    try:
        chrom_str = str(chrom).strip()
        chrom_key = chrom_str
        if chrom_key not in fasta:
            if chrom_key.startswith("chr"):
                chrom_key = chrom_key.replace("chr", "")
            else:
                chrom_key = f"chr{chrom_key}"
            if chrom_key not in fasta:
                return None, None

        chrom_seq = fasta[chrom_key]
        chrom_len = len(chrom_seq)
        ref_u = ref.upper()
        alt_u = alt.upper()
        end = start + len(ref_u) - 1

        left_len = window_size // 2
        left_start = max(1, start - left_len)
        left_flank = str(chrom_seq[left_start - 1 : start - 1]).upper()
        if len(left_flank) < left_len:
            left_flank = "N" * (left_len - len(left_flank)) + left_flank

        need_right = window_size - left_len + max(len(ref_u), len(alt_u)) + 16
        right_end = min(chrom_len, end + need_right)
        right_flank = str(chrom_seq[end : right_end]).upper()

        ref_seq = (left_flank + ref_u + right_flank)[:window_size]
        alt_seq = (left_flank + alt_u + right_flank)[:window_size]

        if len(ref_seq) < window_size:
            ref_seq = ref_seq + "N" * (window_size - len(ref_seq))
        if len(alt_seq) < window_size:
            alt_seq = alt_seq + "N" * (window_size - len(alt_seq))

        if strand == "-":
            ref_seq = reverse_complement(ref_seq)
            alt_seq = reverse_complement(alt_seq)

        return ref_seq, alt_seq
    except Exception:
        return None, None

def get_clinical_interpretation(
    ves: float, 
    alt_maf: float, 
    is_driver: bool = False
) -> Tuple[str, str, str, str]:
    """
    Standard 4-tuple return: (classification, severity, rarity, description).
    """
    # Severity based on VES (Variant Effect Score)
    if ves < 0.02:
        severity = "Thấp (Low Impact)"
        impact_level = "low"
    elif ves < 0.10:
        severity = "Trung bình (Moderate Impact)"
        impact_level = "medium"
    else:
        severity = "Cao (High Impact)"
        impact_level = "high"

    # Rarity based on population allele frequency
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

    # Classification logic
    if is_driver:
        if impact_level == "high" or (impact_level == "medium" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Có khả năng gây bệnh / Đột biến Driver (Likely Pathogenic - Driver Variant)"
            description = (
                "CẢNH BÁO LÂM SÀNG: Biến thể nằm trên gen sinh ung thư quan trọng và có mức tác động biến đổi "
                "đáng kể. Có nguy cơ ảnh hưởng chức năng sinh học."
            )
        elif impact_level == "medium" or (impact_level == "low" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver)"
            description = (
                "Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động ở mức thấp đến trung bình. "
                "Khuyến nghị theo dõi định kỳ và kiểm tra lâm sàng bổ sung."
            )
        else:
            classification = "Có khả năng lành tính (Likely Benign)"
            description = "Biến thể phổ biến trên gen sinh ung thư với tác động rất thấp, ít có khả năng gây bệnh."
    else:
        if impact_level == "low":
            if rarity_level in ["common", "uncommon"]:
                classification = "Lành tính (Benign)"
                description = "Biến thể xuất hiện phổ biến trong quần thể với ảnh hưởng rất thấp. Đây là đa hình tự nhiên."
            else:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể hiếm gặp nhưng có tác động rất thấp, ít có khả năng thay đổi chức năng sinh học."
        elif impact_level == "medium":
            if rarity_level in ["common", "uncommon"]:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể tương đối phổ biến có tác động trung bình, ít khả năng gây bệnh."
            else:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Variant of Uncertain Significance)"
                description = "Biến thể hiếm gặp có tác động ở mức trung bình. Chưa đủ bằng chứng để phân loại."
        else:
            if rarity_level in ["common", "uncommon"]:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Tác động cao phổ biến)"
                description = "Biến thể phổ biến nhưng mô hình ghi nhận tác động biến đổi cao. Cần thêm dữ liệu chức năng."
            else:
                classification = "Có khả năng gây bệnh / Nguy cơ cao (Likely Pathogenic)"
                description = "CẢNH BÁO: Biến thể hiếm gặp có điểm tác động biến đổi cao. Cần đối chiếu thêm dữ liệu lâm sàng."

    return classification, severity, rarity, description

def parse_gt_alleles(gt_str: str) -> list[int]:
    """Parse VCF genotype string (e.g. '0/1', '1/1', '0|0', '1', './.') into integer allele list."""
    if not gt_str or gt_str in [".", "./.", ".|.", "0/0", "0|0", "0"]:
        return [0, 0]
    cleaned = gt_str.replace("|", "/")
    parts = cleaned.split("/")
    alleles = []
    for p in parts:
        p_strip = p.strip()
        if p_strip.isdigit():
            alleles.append(int(p_strip))
        else:
            alleles.append(0)
    if len(alleles) == 1:
        return [alleles[0], alleles[0]]
    return alleles[:2]

DISEASE_TRANSLATIONS: Dict[str, str] = {
    "li-fraumeni syndrome": "Hội chứng Li-Fraumeni (Đa ung thư di truyền)",
    "li-fraumeni syndrome 1": "Hội chứng Li-Fraumeni type 1",
    "tp53-related disorder": "Rối loạn liên quan đột biến gen TP53",
    "hereditary cancer-predisposing syndrome": "Hội chứng khuynh hướng đa ung thư di truyền",
    "adrenocortical carcinoma, hereditary": "Ung thư vỏ thượng thận di truyền",
    "thyroid gland undifferentiated (anaplastic) carcinoma": "Ung thư tuyến giáp thể thoái biến (Anaplastic)",
    "squamous cell carcinoma of the head and neck": "Ung thư biểu mô vảy đầu và cổ (HNSCC)",
    "lung adenocarcinoma": "Ung thư biểu mô tuyến phổi",
    "malignant tumor of breast": "Ung thư vú ác tính",
    "familial cancer of breast": "Ung thư vú có tính chất gia đình",
    "breast and/or ovarian cancer": "Hội chứng ung thư vú và buồng trứng di truyền",
    "ovarian neoplasm": "Khối u buồng trứng ác tính",
    "rhabdomyosarcoma": "U sarcoma cơ vân",
    "colorectal cancer": "Ung thư đại trực tràng",
    "gastric cancer": "Ung thư dạ dày",
    "multiple myeloma": "Đa u tủy xương (Multiple myeloma)",
    "ewing sarcoma": "Sarcoma Ewing (Khối u xương/mô mềm)",
    "desmoplastic small round cell tumor": "U tế bào tròn nhỏ tạo sợi (DSRCT)",
    "diffuse midline glioma, h3 k27m-mutant": "U thần kinh đệm đường giữa lan tỏa (H3 K27M)",
    "diffuse pediatric-type high-grade glioma, h3-wildtype and idh-wildtype": "U thần kinh đệm độ ác tính cao ở trẻ em",
    "hemoglobin s": "Biến thể Huyết sắc tố S (HbS)",
    "hb ss disease": "Bệnh hồng cầu hình liềm (HbSS)",
    "sickle cell-hemoglobin c disease": "Bệnh hồng cầu hình liềm dị hợp tử kép (HbSC)",
    "beta thalassemia": "Bệnh tan máu bẩm sinh Beta-Thalassemia",
    "beta-thalassemia": "Bệnh tan máu bẩm sinh Beta-Thalassemia",
    "beta-thalassemia hbb/lcrb": "Tan máu bẩm sinh Beta-Thalassemia (Vùng LCRB)",
    "alpha thalassemia": "Bệnh tan máu bẩm sinh Alpha-Thalassemia",
    "dominant beta-thalassemia": "Beta-Thalassemia thể trội",
    "heinz body anemia": "Thiếu máu tan máu thể Heinz",
    "hereditary persistence of fetal hemoglobin": "Hội chứng tồn lưu huyết sắc tố bào thai (HPFH)",
    "fetal hemoglobin quantitative trait locus 1": "Locus định lượng huyết sắc tố bào thai HbF",
    "malaria, resistance to": "Đặc tính bảo vệ chống sốt rét",
    "malaria, susceptibility to": "Độ nhạy cảm với sốt rét",
    "hbb-related disorder": "Rối loạn chuỗi beta-globin (HBB)",
    "hereditary breast and ovarian cancer syndrome": "Hội chứng ung thư vú & buồng trứng di truyền (HBOC)",
    "prostate cancer": "Ung thư tuyến tiền liệt",
    "pancreatic cancer": "Ung thư biểu mô tuyến tụy",
    "fanconi anemia": "Bệnh thiếu máu Fanconi di truyền",
    "lynch syndrome": "Hội chứng Lynch (Ung thư đại trực tràng không polyp)",
    "familial adenomatous polyposis": "Bệnh đa polyp tuyến gia đình (FAP)",
    "retinoblastoma": "U nguyên bào võng mạc di truyền",
    "von hippel-lindau syndrome": "Hội chứng Von Hippel-Lindau (VHL)",
    "neurofibromatosis": "U sợi thần kinh di truyền",
    "cowden syndrome": "Hội chứng Cowden (Đột biến gen PTEN)",
}

def clean_and_parse_phenotypes(phenotype_str: Optional[str]) -> list[str]:
    """Clean ClinVar phenotype string: split by | and ;, filter noise, deduplicate and translate."""
    if not phenotype_str:
        return []
    import re
    raw_tokens = re.split(r'[|;]', str(phenotype_str))
    cleaned = []
    seen = set()
    for tok in raw_tokens:
        tok = tok.strip()
        low = tok.lower()
        if not tok or len(tok) < 3:
            continue
        if low in ["not provided", "not specified", "see cases", "inborn genetic diseases", "neoplasm"]:
            continue
        if re.match(r'^\d+\s+conditions?$', low):
            continue
        
        # Translate if found
        trans = tok
        for k, v in DISEASE_TRANSLATIONS.items():
            if low == k or low.startswith(k) or k in low:
                trans = v
                break
        
        dedup_key = trans.lower()
        if dedup_key not in seen:
            seen.add(dedup_key)
            cleaned.append(trans)
            
    return cleaned if cleaned else [str(phenotype_str).replace("|", ", ")]


# =====================================================================
# CURATED CLINICAL GENE PANELS (GRCh38 Coordinates) & SHARED VCF PARSER
# =====================================================================
CANCER_GENES = [
    {
        "name": "TP53", "chrom": "17", "start": 7668402, "end": 7687550, "strand": "-",
        "description": "Gen ức chế khối u TP53 (protein p53 - 'người gác cổng bộ gen'). Liên quan hội chứng Li-Fraumeni và đa ung thư di truyền.",
        "cancers": ["Ung thư vú", "Ung thư xương (Osteosarcoma)", "Bệnh bạch cầu", "Ung thư não", "Ung thư vỏ thượng thận"],
    },
    {
        "name": "BRCA1", "chrom": "17", "start": 43044295, "end": 43125483, "strand": "-",
        "description": "Gen sửa chữa đứt gãy mạch đôi DNA BRCA1. Liên quan hội chứng ung thư vú & buồng trứng di truyền (HBOC).",
        "cancers": ["Ung thư vú di truyền", "Ung thư buồng trứng", "Ung thư tuyến tiền liệt"],
    },
    {
        "name": "BRCA2", "chrom": "13", "start": 32315474, "end": 32400268, "strand": "+",
        "description": "Gen sửa chữa DNA tương tác RAD51 BRCA2. Tăng nguy cơ ung thư vú, buồng trứng, tụy và tuyến tiền liệt.",
        "cancers": ["Ung thư vú (nam & nữ)", "Ung thư buồng trứng", "Ung thư tuyến tụy", "Ung thư tuyến tiền liệt"],
    },
    {
        "name": "PTEN", "chrom": "10", "start": 87863115, "end": 87971930, "strand": "+",
        "description": "Gen ức chế con đường PI3K/AKT PTEN. Liên quan hội chứng Cowden (ung thư vú, tuyến giáp, nội mạc tử cung).",
        "cancers": ["Ung thư vú", "Ung thư tuyến giáp", "Ung thư nội mạc tử cung", "U não (Glioblastoma)"],
    },
    {
        "name": "EGFR", "chrom": "7", "start": 55019017, "end": 55211628, "strand": "+",
        "description": "Thụ thể yếu tố tăng trưởng biểu bì EGFR. Đột biến hoạt hóa phổ biến trong ung thư phổi NSCLC và u nguyên bào keo.",
        "cancers": ["Ung thư phổi không tế bào nhỏ (NSCLC)", "U nguyên bào keo (Glioblastoma)"],
    },
    {
        "name": "KRAS", "chrom": "12", "start": 25205246, "end": 25250929, "strand": "-",
        "description": "GTPase truyền tín hiệu KRAS. Đột biến phổ biến trong ung thư tuyến tụy, đại trực tràng và phổi.",
        "cancers": ["Ung thư tuyến tụy", "Ung thư đại trực tràng", "Ung thư phổi không tế bào nhỏ (NSCLC)"],
    },
    {
        "name": "APC", "chrom": "5", "start": 112707431, "end": 112846251, "strand": "+",
        "description": "Gen APC kiểm soát con đường Wnt/beta-catenin. Đột biến dòng mầm gây bệnh đa polyp tuyến gia đình (FAP).",
        "cancers": ["Ung thư đại trực tràng", "Đa polyp tuyến gia đình (FAP)"],
    },
]

PHARMACOGENOMICS_GENES = [
    {
        "name": "CYP2D6", "chrom": "22", "start": 42126499, "end": 42130930, "strand": "-",
        "description": "Gen chuyển hóa thuốc CYP2D6. Ảnh hưởng lớn đến codeine, tamoxifen và beta-blockers.",
        "drugs": ["Codeine", "Tamoxifen", "Tramadol", "Metoprolol"],
    },
    {
        "name": "CYP2C19", "chrom": "10", "start": 94762681, "end": 94853162, "strand": "+",
        "description": "Gen chuyển hóa thuốc CYP2C19. Quyết định hoạt tính thuốc chống đông clopidogrel (Plavix).",
        "drugs": ["Clopidogrel", "Omeprazole", "Diazepam"],
    },
    {
        "name": "DPYD", "chrom": "1", "start": 97065039, "end": 97908235, "strand": "-",
        "description": "Enzyme phân hủy thuốc hóa trị 5-Fluorouracil. Đột biến nặng gây ngộ độc tủy xương cực kỳ nguy hiểm.",
        "drugs": ["5-Fluorouracil", "Capecitabine", "Tegafur"],
    },
]

LETHAL_X_GENES = [
    {
        "name": "G6PD", "chrom": "X", "start": 154531390, "end": 154552086, "strand": "-",
        "description": "Thiếu men G6PD di truyền liên kết NST X. Đột biến làm mất chức năng gen thiết yếu này ở phôi nam có thể gây tử vong sớm.",
    }
]


def lookup_cancer_gene(chrom: str, pos: int) -> Optional[Dict[str, Any]]:
    chrom_clean = str(chrom).upper().replace("CHR", "")
    for gene in CANCER_GENES:
        if gene["chrom"] == chrom_clean and gene["start"] <= pos <= gene["end"]:
            return gene
    return None


def lookup_gene(chrom: str, pos: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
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


def parse_vcf(vcf_path) -> list[dict]:
    """Parse standard tab- or whitespace-delimited VCF records into dicts."""
    variants = []
    with open(vcf_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
            variants.append({
                "chrom": parts[0].upper().replace("CHR", ""),
                "pos": int(parts[1]),
                "id": parts[2],
                "ref": parts[3].upper(),
                "alt": parts[4].upper(),
                "info": parts[7] if len(parts) > 7 else ".",
            })
    return variants
