# Project CV Summary - Genomic Deep Learning & Clinical Screening System

Here are the polished bullet points and descriptions ready to be copied directly into your CV under the **Projects** or **Experience** section.

---

## 🇺🇸 English Version (Recommended for Tech & Bioinformatics CVs)

### **Lead Deep Learning Engineer / Bioinformatics Project Lead**
*Genomic Variant Effect Prediction & Clinical Screening Pipeline*

*   **System Architecture & Data Engineering**: Built a high-performance genomic pipeline processing **11.9 GB population GVF files** and ClinVar databases. Integrated the **GRCh38 Reference Genome** using indexed fast FASTA parsing to extract 101bp flanking sequences around variants.
*   **Dual-Model Deep Learning Framework**:
    *   Designed a hybrid **ResNet-1D + BiLSTM + Self-Attention** neural network in **PyTorch** mapping 8-channel one-hot genomic input sequences (wild-type vs. mutated alleles).
    *   **Regression Baseline (MAF Predictor)**: Trained a background constraint model to capture global allele frequency distributions (Huber Loss = **0.0065**, MAE = **0.0804**). Addressed low individual-variant correlation (Pearson $r = 0.0530$) due to high biological noise and extreme sparsity in raw allele frequencies by proposing a downstream classification model.
    *   **Clinical Pathogenicity Classifier**: Developed a dedicated downstream classifier to predict clinical significance (Pathogenic vs Benign). Successfully eliminated chromosome data leakage (shortcut learning) by implementing a **chromosome-matched dataset (Chr 5 & 7)**, achieving a robust, unbiased **AUC-ROC of 0.7575** and **AUPRC of 0.7009**.
*   **Full-Stack & Interactive Telemetry Dashboard**:
    *   Developed a high-throughput **FastAPI backend** running asynchronous background training, paired with a modern **React + TypeScript + Vite frontend**.
    *   Implemented a high-performance, **60FPS SVG canvas oscilloscope** for real-time GPU training throughput telemetry, utilizing sub-pixel scrolling and memory-efficient out-of-view canvas tab protection.
*   **Mendelian Simulation Engine**: Developed a simulation module applying Mendelian inheritance patterns to generate simulated offspring genotypes from parental VCF files, predicting pediatric cancer risks and pharmacogenomics traits.

---

## 🇻🇳 Vietnamese Version

### **Kỹ sư Deep Learning / Trưởng nhóm Dự án Tin sinh học**
*Hệ thống Dự đoán Ảnh hưởng Biến thể Di truyền & Sàng lọc Lâm sàng*

*   **Thiết kế Hệ thống & Xử lý Dữ liệu**: Xây dựng pipeline xử lý dữ liệu hệ gen quy mô lớn từ các tệp GVF dân cư (**11.9 GB**) và cơ sở dữ liệu ClinVar. Tích hợp bộ gen tham chiếu **GRCh38** để trích xuất nhanh chuỗi DNA 101bp bao quanh vị trí đột biến.
*   **Kiến trúc Deep Learning Hai Luồng**:
    *   Phát triển mạng neural lai **ResNet-1D + BiLSTM + Self-Attention** bằng **PyTorch**, mã hóa chuỗi gen 8 kênh một-hot (so sánh chuỗi gốc Ref và chuỗi đột biến Alt).
    *   **Mô hình Hồi quy Nền tảng (MAF Predictor)**: Huấn luyện mô hình ước lượng phân phối tần suất alen nền tảng (Huber Loss = **0.0065**, MAE = **0.0804**). Giải thích độ tương quan thấp ở mức biến thể đơn lẻ (Pearson $r = 0.0530$) do nhiễu sinh học cực lớn của dữ liệu MAF thô, từ đó làm tiền đề chuyển dịch sang phân loại có giám sát.
    *   **Bộ Phân loại Bệnh lý Lâm sàng**: Xây dựng mô hình phân loại chuyên biệt đạt hiệu suất thực chất với **AUC-ROC 0.7575** và **AUPRC 0.7009**. Loại bỏ hoàn toàn lỗi rò rỉ dữ liệu nhiễm sắc thể (data leakage/shortcut learning) bằng thiết kế tập dữ liệu **khớp cặp nhiễm sắc thể (Chr 5 & 7)**.
*   **Giao diện Dashboard & Telemetry thời gian thực**:
    *   Xây dựng backend bất đồng bộ **FastAPI** cùng frontend **React + TypeScript + Vite**.
    *   Thiết kế màn hình đo lường hiệu năng huấn luyện GPU dạng oscilloscope bằng đồ họa vector động SVG chạy mượt mà ở **60FPS**, hỗ trợ sub-pixel scrolling và cơ chế chống tràn bộ nhớ (OOM) khi tab trình duyệt không hoạt động.
*   **Mô phỏng Di truyền Mendel**: Lập trình công cụ áp dụng quy luật Mendel để kết hợp gen bố mẹ (VCF) giả định kiểu gen thế hệ con, từ đó đưa ra cảnh báo sớm về các nguy cơ ung thư di truyền hoặc bất tương thích dược lý gen.

