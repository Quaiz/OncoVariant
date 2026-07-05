#!/usr/bin/env python
"""
Streamlit Web Application for DNA Variant Effect Prediction.
Provides a premium graphical user interface to:
1. Run and monitor training with real-time charts (Loss & Correlations).
2. Query coordinates to fetch sequence flanking context, predict effect score (VES),
   and visualize attention hotspots with styled HTML sequence highlight.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import math
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from pyfaidx import Fasta
from Bio.Seq import Seq

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import streamlit as st

# Setup paths
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

st.set_page_config(
    page_title="DNA Variant Effect Dashboard",
    page_icon=None,
    layout="wide"
)

# Custom premium styling
st.markdown("""
<style>
    .metric-box {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #334155;
        text-align: center;
    }
    .highlight-seq {
        font-family: monospace;
        font-size: 14px;
        background-color: #0f172a;
        padding: 10px;
        border-radius: 6px;
        border: 1px solid #1e293b;
        word-break: break-all;
        color: #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

# Cache FASTA genome to load fast
@st.cache_resource
def load_fasta(fasta_path):
    return Fasta(str(fasta_path))

def train_model_gui(config, epochs, batch_size, max_train, max_val, status_placeholder, chart_placeholder):
    base_dir = Path(config.paths.base_dir)
    sequences_path = base_dir / config.paths.sequences_csv
    variants_path = base_dir / config.paths.filtered_variants_csv
    models_dir = base_dir / config.paths.models_dir
    models_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load dataset
    train_dataset = ds_loader.DNAStreamingDataset(
        sequences_path, variants_path, mode="train", max_samples=max_train, use_augmentation=config.training.use_augmentation
    )
    val_dataset = ds_loader.DNAStreamingDataset(
        sequences_path, variants_path, mode="val", max_samples=max_val, use_augmentation=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)

    # Init model
    model = DNAModel(
        seq_len=config.model.seq_len,
        num_classes=config.model.num_classes,
        conv_channels=config.model.conv_channels,
        conv_kernel=config.model.conv_kernel,
        lstm_hidden=config.model.lstm_hidden,
        dropout=config.model.dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    
    use_amp = config.training.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'pearson_r': [], 'spearman_rho': []}
    checkpoint_path = models_dir / "best_model.pth"
    best_loss = float('inf')

    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        train_steps = 0
        
        status_placeholder.info(f"Epoch {epoch}/{epochs} - Huấn luyện mô hình...")
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs, _ = model(batch_x)
                loss = criterion(outputs, batch_y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            train_steps += 1
            
        epoch_train_loss = train_loss / max(1, train_steps)

        # Validation
        model.eval()
        val_loss = 0.0
        val_steps = 0
        all_preds = []
        all_targets = []
        
        status_placeholder.info(f"Epoch {epoch}/{epochs} - Tính toán trên tập validation...")
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs, _ = model(batch_x)
                    loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                val_steps += 1
                all_preds.append(outputs.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
                
        epoch_val_loss = val_loss / max(1, val_steps)
        
        # Calculate stats
        preds_arr = np.concatenate(all_preds).squeeze()
        targets_arr = np.concatenate(all_targets).squeeze()
        
        if np.var(preds_arr) == 0 or np.var(targets_arr) == 0:
            val_pearson = 0.0
            val_spearman = 0.0
        else:
            val_pearson, _ = pearsonr(preds_arr, targets_arr)
            val_spearman, _ = spearmanr(preds_arr, targets_arr)

        # Update best checkpoint
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': epoch_val_loss,
            }, checkpoint_path)

        # Record metrics
        history['epoch'].append(epoch)
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['pearson_r'].append(val_pearson)
        history['spearman_rho'].append(val_spearman)

        # Draw real-time plot in Streamlit
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(history['epoch'], history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(history['epoch'], history['val_loss'], label='Val Loss', marker='x')
        axes[0].set_title('Training & Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('MSE Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(history['epoch'], history['pearson_r'], label='Pearson r', marker='^', color='green')
        axes[1].plot(history['epoch'], history['spearman_rho'], label='Spearman ρ', marker='v', color='purple')
        axes[1].set_title('Correlation Metrics')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Score')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        chart_placeholder.pyplot(fig)
        plt.close()

    status_placeholder.success(f"Huấn luyện hoàn tất! Checkpoint tốt nhất đã được lưu (Val Loss tốt nhất: {best_loss:.4f})")
    return checkpoint_path

def highlight_sequence_html(seq: str, mutated_pos: int, length: int) -> str:
    """Highlights the mutated base in a styled HTML block."""
    left = seq[:mutated_pos]
    center = seq[mutated_pos:mutated_pos + length]
    right = seq[mutated_pos + length:]
    return f"{left}<span style='color: #ef4444; font-weight: bold; text-decoration: underline;'>{center}</span>{right}"

def get_flanking_sequences(fasta, chrom, start, end, ref, alt, strand):
    if chrom not in fasta:
        if f"chr{chrom}" in fasta:
            chrom = f"chr{chrom}"
        else:
            raise KeyError(f"Chromosome {chrom} not found.")
    
    chrom_seq = fasta[chrom]
    chrom_len = len(chrom_seq)
    
    left_start = max(1, start - 50)
    left_flank = str(chrom_seq[left_start - 1: start - 1])
    if len(left_flank) < 50:
        left_flank = 'N' * (50 - len(left_flank)) + left_flank
        
    right_end = min(chrom_len, end + 1 + 50)
    right_flank = str(chrom_seq[end: right_end])
    if len(right_flank) < 50:
        right_flank = right_flank + 'N' * (50 - len(right_flank))
        
    ref_seq = left_flank + ref + right_flank
    alt_seq = left_flank + alt + right_flank
    
    if strand == '-':
        ref_seq = str(Seq(ref_seq).reverse_complement())
        alt_seq = str(Seq(alt_seq).reverse_complement())
        
    return ref_seq, alt_seq

CANCER_GENES = [
    {
        "name": "TP53",
        "chrom": "17",
        "start": 7668402,
        "end": 7687550,
        "strand": "-",
        "description": "Gen ức chế khối u TP53 (mã hóa protein p53 - 'người gác cổng của bộ gen'). Đột biến gây mất chức năng của gen này liên quan đến Hội chứng Li-Fraumeni và làm tăng cực cao nguy cơ mắc nhiều loại ung thư khác nhau như ung thư vú, ung thư xương, và bệnh bạch cầu.",
        "cancers": ["Ung thư vú", "Ung thư xương (Osteosarcoma)", "Bệnh bạch cầu (Leukemia)", "Ung thư brain", "Ung thư vỏ thượng thận"]
    },
    {
        "name": "BRCA1",
        "chrom": "17",
        "start": 43044295,
        "end": 43125483,
        "strand": "+",
        "description": "Gen sửa chữa đứt gãy mạch đôi DNA BRCA1. Đột biến làm tăng đáng kể nguy cơ ung thư vú di truyền và ung thư buồng trứng ở phụ nữ (Hội chứng ung thư vú và buồng trứng di truyền - HBOC).",
        "cancers": ["Ung thư vú di truyền", "Ung thư buồng trứng", "Ung thư tuyến tiền liệt"]
    },
    {
        "name": "BRCA2",
        "chrom": "13",
        "start": 32315474,
        "end": 32400268,
        "strand": "+",
        "description": "Gen tương tác với RAD51 để sửa chữa DNA BRCA2. Đột biến gen này liên quan đến tăng nguy cơ ung thư vú ở cả nam và nữ, ung thư buồng trứng, ung thư tuyến tụy và ung thư tuyến tiền liệt.",
        "cancers": ["Ung thư vú (nam & nữ)", "Ung thư buồng trứng", "Ung thư tuyến tụy", "Ung thư tuyến tiền liệt"]
    },
    {
        "name": "PTEN",
        "chrom": "10",
        "start": 87863115,
        "end": 87971930,
        "strand": "+",
        "description": "Gen phosphatase ức chế con đường PI3K/AKT PTEN. Đột biến gây ra Hội chứng Cowden (đa u lành tính và tăng nguy cơ ung thư vú, tuyến giáp, nội mạc tử cung).",
        "cancers": ["Ung thư vú", "Ung thư tuyến giáp", "Ung thư nội mạc tử cung", "U não (Glioblastoma)"]
    },
    {
        "name": "EGFR",
        "chrom": "7",
        "start": 55019017,
        "end": 55211628,
        "strand": "+",
        "description": "Gen mã hóa thụ thể yếu tố tăng trưởng biểu bì EGFR. Các đột biến hoạt hóa kích thích tế bào tăng sinh không kiểm soát, thường gặp trong ung thư phổi không tế bào nhỏ (NSCLC) và u nguyên bào keo.",
        "cancers": ["Ung thư phổi không tế bào nhỏ (NSCLC)", "U nguyên bào keo (Glioblastoma)"]
    },
    {
        "name": "KRAS",
        "chrom": "12",
        "start": 25205246,
        "end": 25250929,
        "strand": "+",
        "description": "Gen mã hóa GTPase truyền tín hiệu KRAS. Đột biến làm protein luôn ở trạng thái hoạt động, dẫn đến phân chia tế bào liên tục, rất phổ biến trong ung thư tuyến tụy, ung thư đại trực tràng và ung thư phổi.",
        "cancers": ["Ung thư tuyến tụy", "Ung thư đại trực tràng", "Ung thư phổi không tế bào nhỏ (NSCLC)"]
    },
    {
        "name": "APC",
        "chrom": "5",
        "start": 112707431,
        "end": 112846251,
        "strand": "+",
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
        "description": "Thiếu men G6PD di truyền liên kết NST X. Đột biến nặng gây sảy thai phôi nam."
    }
]

def lookup_gene_all(chrom: str, pos: int):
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
            status_fn = st.error
        elif impact_level == "medium" or (impact_level == "low" and rarity_level in ["rare", "ultra-rare"]):
            classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver)"
            description = "Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động biểu hiện RNA ở mức thấp đến trung bình. Khuyến nghị theo dõi định kỳ và kiểm tra lâm sàng bổ sung."
            status_fn = st.warning
        else:
            classification = "Có khả năng lành tính (Likely Benign)"
            description = "Biến thể tương đối phổ biến trên gen sinh ung thư với tác động biểu hiện RNA rất thấp, ít có khả năng gây bệnh lâm sàng."
            status_fn = st.success
    else:
        if impact_level == "low":
            if rarity_level in ["common", "uncommon"]:
                classification = "Lành tính (Benign)"
                description = "Biến thể xuất hiện tương đối phổ biến trong quần thể với ảnh hưởng biểu hiện gen cực thấp. Đây là đa hình tự nhiên."
                status_fn = st.success
            else:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể hiếm gặp nhưng có tác động biểu hiện RNA rất thấp, ít có khả năng thay đổi chức năng sinh học."
                status_fn = st.success
        elif impact_level == "medium":
            if rarity_level in ["common", "uncommon"]:
                classification = "Có khả năng lành tính (Likely Benign)"
                description = "Biến thể tương đối phổ biến có tác động biểu hiện trung bình, ít khả năng gây bệnh."
                status_fn = st.success
            else:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Variant of Uncertain Significance)"
                description = "Biến thể hiếm gặp có tác động biểu hiện RNA ở mức trung bình. Chưa đủ bằng chứng để phân loại là lành tính hay gây bệnh."
                status_fn = st.warning
        else:
            if rarity_level in ["common", "uncommon"]:
                classification = "Chưa rõ ý nghĩa lâm sàng (VUS - Tác động cao phổ biến)"
                description = "Biến thể phổ biến nhưng mô hình ghi nhận tác động biểu hiện RNA cao. Cần thêm dữ liệu chức năng để đánh giá."
                status_fn = st.warning
            else:
                classification = "Có khả năng gây bệnh / Nguy cơ cao (Likely Pathogenic)"
                description = "CẢNH BÁO: Biến thể hiếm gặp có điểm tác động biểu hiện RNA cực kỳ cao. Khả năng cao gây ảnh hưởng nghiêm trọng đến chức năng sinh học của gen."
                status_fn = st.error
                
    return classification, severity, rarity, description, status_fn

# GUI Main Layout
st.title("DNA Variant Effect Prediction Dashboard")
st.write("Bảng điều khiển trực quan hóa dự đoán ảnh hưởng của đột biến di truyền bằng mô hình CNN-BiLSTM-Attention.")

tab_train, tab_predict, tab_patient, tab_offspring = st.tabs(["Huấn luyện mô hình", "Dự đoán ảnh hưởng đột biến", "Phân tích file Gen bệnh nhân (VCF)", "Sàng lọc Di truyền Phôi con"])

# Load config
config = cfg_loader.load_config()

# Tab 1: Huấn luyện
with tab_train:
    st.header("Huấn luyện mô hình học sâu")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Cấu hình siêu tham số (Hyperparameters)")
        epochs = st.slider("Số Epochs", min_value=1, max_value=100, value=config.training.epochs)
        batch_size = st.selectbox("Batch Size", options=[64, 128, 256, 512], index=2)
        
        st.write("---")
        st.write("**Kích thước tập dữ liệu huấn luyện thử nghiệm**")
        max_train = st.number_input("Số dòng Train (để -1 nếu muốn train toàn bộ file 49M dòng)", value=50000, step=5000)
        max_val = st.number_input("Số dòng Validation (để -1 nếu muốn train toàn bộ)", value=10000, step=1000)
        
        start_train_btn = st.button("Bắt đầu huấn luyện", use_container_width=True)

    with col2:
        st.subheader("Tiến độ & Biểu đồ theo dõi thời gian thực")
        status_placeholder = st.empty()
        status_placeholder.info("Nhấn 'Bắt đầu huấn luyện' để xem quá trình chạy.")
        chart_placeholder = st.empty()
        
        # Load and show existing loss curve if exists
        loss_curve_path = Path(config.paths.base_dir) / config.paths.reports_dir / "loss_curve.png"
        if loss_curve_path.exists() and not start_train_btn:
            chart_placeholder.image(str(loss_curve_path), caption="Biểu đồ huấn luyện lần cuối cùng")

    if start_train_btn:
        train_model_gui(config, epochs, batch_size, max_train, max_val, status_placeholder, chart_placeholder)

# Tab 2: Dự đoán
with tab_predict:
    st.header("Dự đoán Variant Effect Score (VES)")
    
    col_input, col_output = st.columns([1, 2])
    
    with col_input:
        st.subheader("Nhập tọa độ biến thể")
        chrom = st.text_input("Chromosome", value="1")
        pos = st.number_input("Vị trí (1-based Position)", value=51478, step=1)
        ref = st.text_input("Reference Allele", value="T").upper()
        alt = st.text_input("Alternate Allele", value="A").upper()
        strand = st.selectbox("Mạch DNA (Strand)", options=["+", "-"])
        
        predict_btn = st.button("Đánh giá biến thể", use_container_width=True)

    with col_output:
        st.subheader("Kết quả dự đoán của mô hình")
        
        checkpoint_path = Path(config.paths.base_dir) / config.paths.models_dir / "best_model.pth"
        if not checkpoint_path.exists():
            st.warning("Chưa tìm thấy file weights của mô hình. Vui lòng chạy huấn luyện trước ở Tab 1!")
        elif predict_btn:
            # 1. Fetch sequence
            base_dir = Path(config.paths.base_dir)
            fasta_path = base_dir / config.paths.fasta_file
            
            try:
                fasta = load_fasta(fasta_path)
                end = pos + len(ref) - 1
                ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand)
            except Exception as e:
                st.error(f"Lỗi truy vấn chuỗi genome: {e}")
                st.stop()
                
            # Show sequence highlighting
            st.write("**Trình tự Context (chuỗi Ref):**")
            st.markdown(f"<div class='highlight-seq'>{highlight_sequence_html(ref_seq, 50, len(ref))}</div>", unsafe_allow_html=True)
            
            st.write("**Trình tự Context (chuỗi Alt đột biến):**")
            st.markdown(f"<div class='highlight-seq'>{highlight_sequence_html(alt_seq, 50, len(alt))}</div>", unsafe_allow_html=True)
            
            # 2. Run model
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
            
            # Predict
            ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
            alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
            
            with torch.no_grad():
                ref_pred, ref_attn = model(ref_tensor)
                alt_pred, alt_attn = model(alt_tensor)
                
                ref_pred_val = ref_pred.item()
                alt_pred_val = alt_pred.item()
                ves = abs(ref_pred_val - alt_pred_val)
                
                ref_maf = max(0.0, 10**ref_pred_val - 1e-5)
                alt_maf = max(0.0, 10**alt_pred_val - 1e-5)

            # Display metrics
            st.write("---")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Predicted Ref MAF", f"{ref_maf:.6f}", f"Log-MAF: {ref_pred_val:.4f}")
            with m2:
                st.metric("Predicted Alt MAF", f"{alt_maf:.6f}", f"Log-MAF: {alt_pred_val:.4f}", delta_color="inverse")
            with m3:
                st.metric("Variant Effect Score (VES)", f"{ves:.6f}")
                
            # Query cancer gene database
            gene_info = lookup_cancer_gene(chrom, pos)
            is_driver = gene_info is not None
            
            classification, severity, rarity, description, status_fn = get_clinical_interpretation(ves, alt_maf, is_driver=is_driver)
            
            # Show a nice alert box
            status_fn(f"**Phân loại biến thể**: {classification}")
            
            st.markdown(f"""
            *   **Mức độ ảnh hưởng sinh học (VES Impact)**: {severity}
            *   **Độ hiếm trong quần thể (MAF Frequency)**: {rarity}
            *   **Chi tiết chẩn đoán**: {description}
            """)
            
            # Query cancer gene database
            gene_info = lookup_cancer_gene(chrom, pos)
            if gene_info:
                st.write("---")
                st.subheader(f"Thông tin Gen Đích: {gene_info['name']}")
                st.markdown(f"**Mô tả chức năng**: {gene_info['description']}")
                
                # Custom cancer warning based on VES
                if ves >= 0.15:
                    st.error(f"CẢNH BÁO LÂM SÀNG: Đột biến này nằm trên gen {gene_info['name']} và có điểm tác động biểu hiện RNA cao (VES = {ves:.6f}). Đột biến có thể ảnh hưởng nặng đến chức năng của gen, làm tăng đáng kể nguy cơ tiến triển các bệnh lý liên quan: {', '.join(gene_info['cancers'])}.")
                elif ves >= 0.05:
                    st.warning(f"LƯU Ý THEO DÕI: Đột biến nằm trên gen {gene_info['name']} với mức tác động trung bình (VES = {ves:.6f}). Khuyên nghị theo dõi hoặc kiểm nghiệm thêm để đánh giá nguy cơ đối với: {', '.join(gene_info['cancers'])}.")
                else:
                    st.info(f"Đột biến nằm trên gen {gene_info['name']} nhưng có tác động biểu hiện RNA thấp (VES = {ves:.6f}), ít có khả năng thay đổi chức năng sinh học của gen.")
            
            # Sex-linked chromosome annotation
            chrom_upper = str(chrom).upper().replace("CHR", "")
            if chrom_upper in ["X", "Y"]:
                st.write("---")
                st.subheader("Di truyền liên kết giới tính")
                if chrom_upper == "X":
                    st.info("Biến thể nằm trên nhiễm sắc thể X. Đột biến này sẽ biểu hiện tác động trực tiếp và mạnh mẽ hơn ở nam giới (kiểu gen XY) do nam giới chỉ có một nhiễm sắc thể X và không có alen lành tính bù trừ.")
                else:
                    st.info("Biến thể nằm trên nhiễm sắc thể Y. Đột biến này chỉ di truyền dọc từ bố sang con trai, có khả năng ảnh hưởng đến chức năng sinh sản ở nam giới.")
                
            # Attention weights chart
            st.write("---")
            st.subheader("Bản đồ chú ý của mô hình (Attention Map Hotspots)")
            st.write("Các nucleotide được mô hình phân tích sâu nhất (Top 5 vùng attention cao nhất):")
            
            ref_attn_np = ref_attn.squeeze().cpu().numpy()
            top_indices = np.argsort(ref_attn_np)[-5:][::-1]
            
            hotspots_df = []
            for rank, idx in enumerate(top_indices, 1):
                base_pos_start = idx * 2
                base_pos_end = base_pos_start + 1
                sub_seq = ref_seq[base_pos_start:base_pos_end+1]
                weight = ref_attn_np[idx]
                hotspots_df.append({
                    "Rank": rank,
                    "Vị trí trên chuỗi": f"{base_pos_start}-{base_pos_end}",
                    "Đoạn trình tự (Subsequence)": sub_seq,
                    "Trọng số chú ý (Attention Weight)": float(weight)
                })
                
            st.table(pd.DataFrame(hotspots_df))
            
            # Simple bar chart of attention weights across the entire sequence
            st.bar_chart(ref_attn_np)

# Tab 3: Phân tích Gen bệnh nhân
with tab_patient:
    st.header("Chẩn đoán Phân tích File Gen Bệnh nhân (VCF)")
    st.write("Tải lên hoặc chọn một file VCF (Variant Call Format) thực tế của bệnh nhân để kiểm tra các đột biến trên các gen sinh ung thư chính, chấm điểm VES và tính toán điểm Nguy cơ Đa gen (PRS).")
    
    checkpoint_path = Path(config.paths.base_dir) / config.paths.models_dir / "best_model.pth"
    if not checkpoint_path.exists():
        st.warning("Chưa tìm thấy file weights của mô hình. Vui lòng chạy huấn luyện trước ở Tab 1!")
    else:
        try:
            analyze_module = importlib.import_module("07_analyze_patient")
            parse_vcf = analyze_module.parse_vcf
            lookup_cancer_gene = analyze_module.lookup_cancer_gene
            CANCER_GENES = analyze_module.CANCER_GENES
        except Exception as e:
            st.error(f"Không thể nạp module phân tích: {e}")
            st.stop()
            
        col_vcf_in, col_vcf_out = st.columns([1, 2])
        
        with col_vcf_in:
            st.subheader("Nguồn dữ liệu VCF")
            local_vcfs = list(Path("data").glob("*.vcf")) + list(Path(".").glob("*.vcf"))
            vcf_options = [str(p) for p in local_vcfs]
            
            selected_vcf = st.selectbox("Chọn file VCF mẫu trong dự án", options=vcf_options if vcf_options else ["Không tìm thấy file .vcf"])
            uploaded_vcf = st.file_uploader("Hoặc tải lên file VCF của riêng bạn (.vcf)", type=["vcf"])
            
            st.write("---")
            run_analysis_btn = st.button("Bắt đầu Phân tích Hệ Gen", use_container_width=True)
            
        with col_vcf_out:
            st.subheader("Báo cáo Chẩn đoán Sinh học")
            
            if run_analysis_btn:
                target_vcf_path = None
                if uploaded_vcf is not None:
                    temp_dir = Path(config.paths.base_dir) / "data" / "temp"
                    temp_dir.mkdir(exist_ok=True, parents=True)
                    target_vcf_path = temp_dir / uploaded_vcf.name
                    with open(target_vcf_path, "wb") as f:
                        f.write(uploaded_vcf.getbuffer())
                elif selected_vcf and selected_vcf != "Không tìm thấy file .vcf":
                    target_vcf_path = Path(selected_vcf)
                    
                if target_vcf_path is None or not target_vcf_path.exists():
                    st.error("Vui lòng tải lên hoặc chọn một file VCF hợp lệ!")
                else:
                    with st.spinner("Đang phân tích các biến thể và tính toán điểm PRS bằng mô hình AI..."):
                        variants = parse_vcf(target_vcf_path)
                        if not variants:
                            st.warning("File VCF không chứa bất kỳ biến thể hợp lệ nào.")
                        else:
                            fasta_path = Path(config.paths.base_dir) / config.paths.fasta_file
                            fasta = load_fasta(fasta_path)
                            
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
                            
                            results = []
                            prs_score = 0.0
                            driver_hits = 0
                            pathogenic_count = 0
                            vus_count = 0
                            
                            progress_bar = st.progress(0.0)
                            for idx, var in enumerate(variants):
                                chrom = var["chrom"]
                                pos = var["pos"]
                                ref = var["ref"]
                                alt = var["alt"]
                                
                                clinvar_rec = query_clinvar(chrom, pos, ref, alt)
                                gene_info = lookup_cancer_gene(chrom, pos)
                                
                                # Process if in ClinVar OR in cancer panel
                                if not clinvar_rec and not gene_info:
                                    progress_bar.progress((idx + 1) / len(variants))
                                    continue
                                    
                                strand = "+"
                                if gene_info and gene_info.get("strand", "+") == "-":
                                    strand = "-"
                                    
                                try:
                                    end = pos + len(ref) - 1
                                    ref_seq, alt_seq = get_flanking_sequences(fasta, chrom, pos, end, ref, alt, strand)
                                    ref_tensor = ds_loader.one_hot_encode(ref_seq).unsqueeze(0).to(device)
                                    alt_tensor = ds_loader.one_hot_encode(alt_seq).unsqueeze(0).to(device)
                                    
                                    with torch.no_grad():
                                        ref_pred, _ = model(ref_tensor)
                                        alt_pred, _ = model(alt_tensor)
                                        ves = abs(ref_pred.item() - alt_pred.item())
                                        alt_maf = max(0.0, 10**alt_pred.item() - 1e-5)
                                        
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
                                        "Gene": gene_name,
                                        "Nhiễm sắc thể": f"chr{chrom}",
                                        "Vị trí": pos,
                                        "Đột biến": f"{ref} > {alt}",
                                        "Điểm VES": ves,
                                        "Tần suất (MAF)": alt_maf,
                                        "Phân loại Lâm sàng": classification,
                                        "Thông tin chi tiết": description,
                                        "is_driver": is_driver
                                    })
                                except Exception as e:
                                    pass
                                
                                progress_bar.progress((idx + 1) / len(variants))
                                
                            progress_bar.empty()
                            
                            if prs_score >= 0.3 or pathogenic_count > 0:
                                st.error(f"**Kết luận**: Bệnh nhân ở mức **NGUY CƠ CAO (High Disease Susceptibility)**")
                            elif prs_score >= 0.1 or vus_count > 0:
                                st.warning(f"**Kết luận**: Bệnh nhân ở mức **Nguy cơ trung bình (Moderate Disease Susceptibility)**")
                            else:
                                st.success(f"**Kết luận**: Bệnh nhân ở mức **Nguy cơ thấp (Low Risk)**")
                                
                            m1, m2, m3 = st.columns(3)
                            with m1:
                                st.metric("Điểm Nguy cơ Ung thư Đa gen (PRS)", f"{prs_score:.6f}")
                            with m2:
                                st.metric("Đột biến trên Gen sinh ung", f"{driver_hits}")
                            with m3:
                                st.metric("Tổng đột biến lâm sàng đột biến khác", f"{len(results)}")
                                
                            st.write("---")
                            
                            if results:
                                df_res = pd.DataFrame(results)
                                df_drivers = df_res[df_res["is_driver"]].drop(columns=["is_driver"])
                                df_other = df_res[~df_res["is_driver"]].drop(columns=["is_driver"])
                                
                                st.subheader("1. Các biến thể thuộc Gen sinh ung thư đích (Cancer Panel)")
                                if df_drivers.empty:
                                    st.info("Không phát hiện đột biến di truyền đích trên các gen sinh ung chính.")
                                else:
                                    st.table(df_drivers)
                                    st.write("**Mức độ ảnh hưởng (VES) theo từng đột biến gen sinh ung:**")
                                    chart_df = df_drivers.set_index("Gene")[["Điểm VES"]]
                                    st.bar_chart(chart_df)
                                    
                                st.subheader("2. Các biến thể di truyền lâm sàng khác (Phát hiện qua ClinVar)")
                                if df_other.empty:
                                    st.info("Không phát hiện thêm đột biến gây bệnh nào khác được chú giải trong ClinVar.")
                                else:
                                    st.table(df_other)
                            else:
                                st.info("Không phát hiện bất kỳ biến thể di truyền bất thường nào trên gen đích hoặc ClinVar.")
                                df_drivers = pd.DataFrame()
                                
                            md_report = f"# Báo cáo Chẩn đoán Gen Bệnh nhân (ClinVar + AI)\n\n"
                            md_report += f"*   **Điểm PRS Ung thư**: {prs_score:.6f}\n"
                            md_report += f"*   **Tổng số biến thể được phân tích**: {len(variants)}\n"
                            md_report += f"*   **Số đột biến gây bệnh phát hiện**: {pathogenic_count}\n"
                            md_report += f"*   **Số đột biến VUS**: {vus_count}\n\n"
                            
                            if results:
                                md_report += "## Chi tiết các biến thể phát hiện\n"
                                headers = [h for h in results[0].keys() if h != "is_driver"]
                                md_report += "| " + " | ".join(headers) + " |\n"
                                md_report += "| " + " | ".join(["---"] * len(headers)) + " |\n"
                                for r in results:
                                    md_report += "| " + " | ".join(str(r[h]) for h in headers) + " |\n"
                            
                            st.write("---")
                            st.download_button(
                                label="Tải xuống Báo cáo Lâm sàng (.md)",
                                data=md_report,
                                file_name=f"patient_{target_vcf_path.stem}_report.md",
                                mime="text/markdown"
                            )
import sqlite3

def query_clinvar(chrom: str, pos: int, ref: str, alt: str):
    db_path = Path("data/clinvar.db")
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


def parse_vcf_genotype_app(source):

    if hasattr(source, "getvalue"):
        lines = source.getvalue().decode("utf-8").splitlines()
    else:
        with open(source, "r", encoding="utf-8") as f:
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

with tab_offspring:
    st.header("Sàng lọc Di truyền Phôi con (Offspring Screening)")
    st.write("Mô phỏng phối hợp kiểu gen của Bố Mẹ để đánh giá tỷ lệ giới tính phôi con, nguy cơ ung thư và khả năng tương thích thuốc.")
    
    col_f, col_m = st.columns(2)
    vcf_files = [str(p) for p in Path(config.paths.base_dir).glob("data/*.vcf")]
    
    with col_f:
        st.subheader("Dữ liệu di truyền của Bố")
        father_vcf_sel = st.selectbox("Chọn file VCF của Bố trong dự án", [""] + vcf_files, key="father_vcf_sel_os")
        father_uploaded = st.file_uploader("Hoặc tải lên file VCF của Bố (.vcf)", type=["vcf"], key="father_uploaded_os")
        
    with col_m:
        st.subheader("Dữ liệu di truyền của Mẹ")
        mother_vcf_sel = st.selectbox("Chọn file VCF của Mẹ trong dự án", [""] + vcf_files, key="mother_vcf_sel_os")
        mother_uploaded = st.file_uploader("Hoặc tải lên file VCF của Mẹ (.vcf)", type=["vcf"], key="mother_uploaded_os")
        
    num_simulations = st.slider("Số lượng phôi mô phỏng (Monte Carlo)", min_value=50, max_value=500, value=200, step=50, key="num_sim_os")
    
    start_sim = st.button("Bắt đầu Sàng lọc & Mô phỏng Phôi", key="start_sim_os")
    
    if start_sim:
        father_source = father_uploaded if father_uploaded is not None else (father_vcf_sel if father_vcf_sel else None)
        mother_source = mother_uploaded if mother_uploaded is not None else (mother_vcf_sel if mother_vcf_sel else None)
        
        if not father_source or not mother_source:
            st.error("Vui lòng chọn hoặc tải lên đầy đủ file VCF của cả Bố và Mẹ.")
        else:
            fasta_path = Path(config.paths.base_dir) / config.paths.fasta_file
            checkpoint_path = Path(config.paths.base_dir) / config.paths.models_dir / "best_model.pth"
            
            if not fasta_path.exists() or not checkpoint_path.exists():
                st.error("Không tìm thấy Reference FASTA hoặc Model checkpoint. Vui lòng hoàn thành bước huấn luyện trước.")
            else:
                with st.spinner("Đang khởi tạo tài nguyên sinh học tham chiếu..."):
                    fasta = load_fasta(fasta_path)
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
                    
                with st.spinner("Đang phân tích cấu trúc kiểu gen của Bố Mẹ..."):
                    father_vars = parse_vcf_genotype_app(father_source)
                    mother_vars = parse_vcf_genotype_app(mother_source)
                    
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
                    st.warning("Không tìm thấy biến thể dị hợp/đồng hợp đột biến nào ở Bố hoặc Mẹ tại các vị trí đích.")
                else:
                    # Precompute predictions
                    pred_status = st.empty()
                    pred_status.info(f"Đang đối chiếu ClinVar và chấm điểm di truyền cho {len(merged_loci)} locus biến thể...")
                    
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
                            
                            with torch.no_grad():
                                ref_pred, _ = model(ref_tensor)
                                alt_pred, _ = model(alt_tensor)
                                ves = abs(ref_pred.item() - alt_pred.item())
                                alt_maf = max(0.0, 10**alt_pred.item() - 1e-5)
                                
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
                        except:
                            continue
                            
                    pred_status.empty()
                    
                    # Simulation
                    sim_status = st.empty()
                    sim_progress = st.progress(0.0)
                    
                    sim_embryos = []
                    death_events = []
                    
                    for sim_idx in range(num_simulations):
                        sim_progress.progress((sim_idx + 1) / num_simulations)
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
                                
                            # Check X-linked lethality (G6PD / DMD / etc.)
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
                                "alt_maf": pred["alt_maf"],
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
                            
                    sim_status.empty()
                    sim_progress.empty()
                    
                    # Display metrics
                    viable_embryos = [e for e in sim_embryos if e["is_viable"]]
                    total_viable = len(viable_embryos)
                    males_viable = len([e for e in viable_embryos if e["sex"] == "Nam"])
                    females_viable = len([e for e in viable_embryos if e["sex"] == "Nữ"])
                    
                    st.success("Mô phỏng hoàn tất!")
                    
                    st.subheader("Mục 1: Tỷ lệ Giới tính & Khả năng sống sót của Phôi")
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.metric("Tổng phôi sống sót", f"{total_viable} / {num_simulations}")
                    with m2:
                        st.metric("Tỷ lệ phôi Nam", f"{males_viable / max(1, total_viable)*100:.1f}%")
                    with m3:
                        st.metric("Tỷ lệ phôi Nữ", f"{females_viable / max(1, total_viable)*100:.1f}%")
                        
                    if len(death_events) > 0:
                        st.warning(f"⚠️ **CẢNH BÁO DI TRUYỀN**: Phát hiện {len(death_events)} sự kiện sảy thai phôi Nam do đột biến liên kết X từ Mẹ. Nguyên nhân: {death_events[0]}")
                        
                    # Sex ratio bar chart
                    sex_data = pd.DataFrame({
                        "Giới tính": ["Nam", "Nữ"],
                        "Số phôi sống sót": [males_viable, females_viable]
                    })
                    st.bar_chart(sex_data.set_index("Giới tính"))
                    
                    st.write("---")
                    st.subheader("Mục 2: Phân tích Nguy cơ Đa gen (Cancer PRS) của Con")
                    
                    # Compute average PRS per gene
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
                    
                    st.metric("Điểm PRS trung bình của con", f"{total_avg_prs:.6f}")
                    
                    if total_avg_prs >= 0.1:
                        st.error("**Đánh giá nguy cơ ung thư tích lũy**: **NGUY CƠ CAO** (Cần kiểm tra tiền sản chuyên sâu)")
                    elif total_avg_prs >= 0.05:
                        st.warning("**Đánh giá nguy cơ ung thư tích lũy**: **Nguy cơ trung bình**")
                    else:
                        st.success("**Đánh giá nguy cơ ung thư tích lũy**: **Nguy cơ thấp**")
                        
                    prs_df = pd.DataFrame({
                        "Gen sinh ung": list(avg_gene_ves.keys()),
                        "Điểm VES trung bình": list(avg_gene_ves.values())
                    })
                    st.bar_chart(prs_df.set_index("Gen sinh ung"))
                    
                    st.write("---")
                    st.subheader("Mục 3: Dự báo Dược lý học di truyền (Pharmacogenomics) cho Con")
                    
                    # Classify PGx genes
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
                            phenotype = "Chuyển hóa bình thường (Normal Metabolizer)"
                            recommendation = "Liều dùng thông thường theo hướng dẫn lâm sàng tiêu chuẩn."
                        else:
                            phenotype = "Chuyển hóa kém (Poor Metabolizer)"
                            if g_name == "CYP2D6":
                                recommendation = "Tránh dùng Codeine/Tramadol (nguy cơ ngộ độc hoặc không có tác dụng). Cân nhắc dùng NSAIDs hoặc Morphine thay thế."
                            elif g_name == "CYP2C19":
                                recommendation = "Hiệu quả clopidogrel (Plavix) giảm đáng kể, tăng nguy cơ huyết khối. Khuyến nghị dùng Prasugrel hoặc Ticagrelor."
                            else: # DPYD
                                recommendation = "⚠️ CẢNH BÁO: Chống chỉ định dùng 5-Fluorouracil, Capecitabine. Nguy cơ nhiễm độc tủy xương cực kỳ nặng gây nguy hiểm tính mạng."
                                
                        pgx_results.append({
                            "Gen chuyển hóa": g_name,
                            "Trạng thái di truyền của con": phenotype,
                            "Thuốc bị ảnh hưởng": g_drugs,
                            "Khuyến nghị lâm sàng": recommendation
                        })
                        
                    st.table(pd.DataFrame(pgx_results))
                    
                    st.write("---")
                    st.subheader("Mục 4: Sàng lọc các Bệnh lý Di truyền lâm sàng khác (từ ClinVar)")
                    
                    # Calculate other disease risks in simulated offspring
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
                                    "inheritance": "Di truyền lặn (Recessive)" if chrom != "X" else "Liên kết NST X"
                                }
                                if gene in ["TP53", "BRCA1", "BRCA2", "PTEN", "APC"]:
                                    risk_summary[disease_name]["inheritance"] = "Di truyền trội (Dominant)"
                                    
                            risk_summary[disease_name]["total"] += 1
                            inheritance = risk_summary[disease_name]["inheritance"]
                            
                            if inheritance == "Di truyền trội (Dominant)":
                                if gt in ["1/1", "0/1", "1/0", "1"]:
                                    risk_summary[disease_name]["affected"] += 1
                            elif inheritance == "Liên kết NST X":
                                if is_male:
                                    if gt == "1":
                                        risk_summary[disease_name]["affected"] += 1
                                else:
                                    if gt in ["0/1", "1/0"]:
                                        risk_summary[disease_name]["carrier"] += 1
                                    elif gt == "1/1":
                                        risk_summary[disease_name]["affected"] += 1
                            else: # Autosomal Recessive
                                if gt == "1/1":
                                    risk_summary[disease_name]["affected"] += 1
                                elif gt in ["0/1", "1/0"]:
                                    risk_summary[disease_name]["carrier"] += 1
                                    
                    report_rows = []
                    for disease, stats in risk_summary.items():
                        pct_affected = (stats["affected"] / total_viable) * 100
                        pct_carrier = (stats["carrier"] / total_viable) * 100
                        report_rows.append({
                            "Bệnh lý / Hội chứng": disease,
                            "Gen liên quan": stats["gene"],
                            "Kiểu di truyền": stats["inheritance"],
                            "Tỷ lệ Phôi mắc bệnh (Bị ảnh hưởng)": f"{pct_affected:.1f}%",
                            "Tỷ lệ Phôi mang gen bệnh (Carrier)": f"{pct_carrier:.1f}%" if stats["inheritance"] != "Di truyền trội (Dominant)" else "-"
                        })
                        
                    if report_rows:
                        st.table(pd.DataFrame(report_rows))
                    else:
                        st.info("Không phát hiện nguy cơ di truyền các bệnh lý ClinVar khác ở phôi con.")
                        
                    # Download report
                    md_rep = f"# Báo cáo Sàng lọc Di truyền Phôi con (Offspring Screening)\n\n"
                    md_rep += f"Mô phỏng {num_simulations} phôi ảo dựa trên kiểu gen của Bố Mẹ.\n\n"
                    md_rep += f"## 1. Khả năng sống sót & Tỷ lệ Giới tính\n"
                    md_rep += f"*   Tổng phôi sống sót: {total_viable} / {num_simulations}\n"
                    md_rep += f"*   Tỷ lệ phôi Nam sống sót: {males_viable / max(1, total_viable)*100:.1f}%\n"
                    md_rep += f"*   Tỷ lệ phôi Nữ sống sót: {females_viable / max(1, total_viable)*100:.1f}%\n"
                    if len(death_events) > 0:
                        md_rep += f"*   Cảnh báo sảy thai phôi Nam: Có đột biến tử vong liên kết NST X từ Mẹ.\n"
                    md_rep += f"\n## 2. Nguy cơ Ung thư di truyền của Con\n"
                    md_rep += f"*   Điểm PRS trung bình của con: {total_avg_prs:.6f}\n"
                    md_rep += f"\n## 3. Báo cáo Dược lý học di truyền\n"
                    for r in pgx_results:
                        md_rep += f"### Gen {r['Gen chuyển hóa']}\n"
                        md_rep += f"*   Trạng thái kiểu hình của con: **{r['Trạng thái di truyền của con']}**\n"
                        md_rep += f"*   Thuốc bị ảnh hưởng: {r['Thuốc bị ảnh hưởng']}\n"
                        md_rep += f"*   Khuyến nghị điều trị: {r['Khuyến nghị lâm sàng']}\n\n"
                        
                    if report_rows:
                        md_rep += f"\n## 4. Nguy cơ mắc các Bệnh lý Di truyền Khác (ClinVar)\n"
                        for r in report_rows:
                            md_rep += f"### Bệnh lý: {r['Bệnh lý / Hội chứng']}\n"
                            md_rep += f"*   Gen liên quan: {r['Gen liên quan']} | Kiểu di truyền: {r['Kiểu di truyền']}\n"
                            md_rep += f"*   Tỷ lệ phôi mắc bệnh: **{r['Tỷ lệ Phôi mắc bệnh (Bị ảnh hưởng)']}**\n"
                            md_rep += f"*   Tỷ lệ phôi mang gen lành (Carrier): **{r['Tỷ lệ Phôi mang gen bệnh (Carrier)']}**\n\n"
                            
                    st.write("---")
                    st.download_button(
                        label="Tải xuống Báo cáo Phôi con (.md)",
                        data=md_rep,
                        file_name="offspring_screening_report.md",
                        mime="text/markdown"
                    )
