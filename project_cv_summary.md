# Project CV Summary - Genomic Deep Learning & Clinical Screening System

Here are the polished bullet points and descriptions ready to be copied directly into your CV under the **Projects** or **Experience** section.

---

## 🇺🇸 English Version (Recommended for Tech & Bioinformatics CVs)

### **Lead Deep Learning Engineer / Bioinformatics Project Lead**
*Genomic Variant Effect Prediction & Clinical Screening Pipeline*

*   **System Architecture & Data Engineering**: Built a high-performance genomic pipeline processing **11.9 GB population GVF files** and ClinVar databases. Integrated the **GRCh38 Reference Genome** using indexed fast FASTA parsing to extract 101bp flanking sequences around variants.
*   **Dual-Model Deep Learning Framework**:
    *   Designed a hybrid **ResNet-1D + BiLSTM + Self-Attention** neural network in **PyTorch** mapping 8-channel one-hot genomic input sequences (wild-type vs. mutated alleles).
    *   **Regression (MAF Predictor)**: Optimized using a custom combination of **Huber Loss** and **Pearson Correlation Loss** to predict raw Minor Allele Frequency (MAF $\in [0, 0.5]$), achieving a stable Huber Loss of **0.0065** and Mean Absolute Error (MAE) of **0.0804**.
    *   **Classification (Clinical Pathogenicity)**: Trained a dedicated classifier to distinguish pathogenic clinical mutations from benign polymorphisms. Successfully countered chromosome data leakage (shortcut learning) by designing a **chromosome-matched dataset (Chr 5 & 7)**, achieving a robust, unbiased **AUC-ROC of 0.7575** and **AUPRC of 0.7009**.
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
    *   **Hồi quy (Dự đoán Tần suất Alen - MAF)**: Tối ưu bằng hàm loss kết hợp **Huber Loss** và **Pearson Correlation Loss**, đạt Huber Loss **0.0065** và sai số tuyệt đối trung bình (MAE) **0.0804**.
    *   **Phân loại (Độ gây bệnh ClinVar)**: Xây dựng bộ phân loại chuyên biệt đạt **AUC-ROC 0.7575** và **AUPRC 0.7009**. Giải quyết triệt để lỗi rò rỉ dữ liệu (data leakage) trên nhiễm sắc thể bằng kỹ thuật **Chromosome-Matching (Chr 5 & 7)** để đảm bảo mô hình có khả năng tổng quát hóa sinh học thực chất.
*   **Giao diện Dashboard & Telemetry thời gian thực**:
    *   Xây dựng backend bất đồng bộ **FastAPI** cùng frontend **React + TypeScript + Vite**.
    *   Thiết kế màn hình đo lường hiệu năng huấn luyện GPU (throughput telemetry) dạng oscilloscope bằng đồ họa vector động SVG chạy mượt mà ở **60FPS**, hỗ trợ sub-pixel scrolling và cơ chế chống tràn bộ nhớ (OOM) khi tab trình duyệt không hoạt động.
*   **Mô phỏng Di truyền Mendel**: Lập trình công cụ áp dụng quy luật Mendel để kết hợp gen bố mẹ (VCF) giả định kiểu gen thế hệ con, từ đó đưa ra cảnh báo sớm về các nguy cơ ung thư di truyền hoặc bất tương thích dược lý gen.
