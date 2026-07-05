# Báo cáo Chẩn đoán Gen Bệnh nhân: sample_patient.vcf

Hệ thống đã phân tích bộ gen của bệnh nhân trên hệ tọa độ chuẩn **GRCh38** sử dụng mô hình học sâu **CNN-BiLSTM-Attention** dự báo tác động biểu hiện RNA của các biến thể đột biến.

## 1. Kết quả Chẩn đoán Tổng quan

*   **Mức độ nguy cơ tích lũy**: **Nguy cơ cao (High Risk)**
*   **Điểm Nguy cơ Đa gen (Polygenic Risk Score - PRS)**: **0.002112** (Tổng VES của các đột biến thuộc gen sinh ung thư)
*   **Số đột biến phát hiện**: 4
*   **Đột biến nằm trên Gen sinh ung thư (Oncogenes/Tumor Suppressors)**: 2
    *   *Số biến thể có khả năng gây bệnh (Likely Pathogenic)*: **2**
    *   *Số biến thể chưa rõ ý nghĩa (VUS)*: **2**

## 2. Chi tiết các Đột biến trên các Gen sinh Ung thư chính

| Gen | Nhiễm sắc thể | Vị trí (Position) | Đột biến | Điểm VES | Tần suất (MAF) | Phân loại Lâm sàng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TP53** | chr17 | 7673802 | C > T | 0.001261 | 0.000727 | Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver) |
| **BRCA1** | chr17 | 43044295 | T > C | 0.000852 | 0.000751 | Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver) |

## 3. Chi tiết Đánh giá Tác động Sinh học và Khuyến nghị

### Biến thể rs_dummy1 (chr1:51478 T > A)
*   **Phân loại sinh học**: Có khả năng lành tính (Likely Benign) (VES = 0.000558, MAF = 0.000765)
*   **Chi tiết chẩn đoán**: Biến thể hiếm gặp nhưng có tác động biểu hiện RNA rất thấp, ít có khả năng thay đổi chức năng sinh học.

### Biến thể rs121912651 (chr17:7673802 C > T)
*   **Gen bị ảnh hưởng**: **TP53**
*   **Phân loại sinh học**: Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver) (VES = 0.001261, MAF = 0.000727)
*   **Chi tiết chẩn đoán**: Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động biểu hiện RNA ở mức thấp đến trung bình. Khuyến nghị theo dõi định kỳ và kiểm tra lâm sàng bổ sung.
*   **Khuyến nghị lâm sàng**: Biến thể nằm trong vùng xám lâm sàng. Khuyến nghị theo dõi sức khỏe tổng quát và thu thập tiền sử bệnh án gia đình.

### Biến thể rs1799949 (chr17:43044295 T > C)
*   **Gen bị ảnh hưởng**: **BRCA1**
*   **Phân loại sinh học**: Chưa rõ ý nghĩa lâm sàng (VUS - Theo dõi Driver) (VES = 0.000852, MAF = 0.000751)
*   **Chi tiết chẩn đoán**: Biến thể hiếm gặp nằm trên gen sinh ung thư đích nhưng có tác động biểu hiện RNA ở mức thấp đến trung bình. Khuyến nghị theo dõi định kỳ và kiểm tra lâm sàng bổ sung.
*   **Khuyến nghị lâm sàng**: Biến thể nằm trong vùng xám lâm sàng. Khuyến nghị theo dõi sức khỏe tổng quát và thu thập tiền sử bệnh án gia đình.

### Biến thể rs_dummy_x (chrX:155022492 G > A)
*   **Phân loại sinh học**: Có khả năng lành tính (Likely Benign) (VES = 0.000668, MAF = 0.000747)
*   **Chi tiết chẩn đoán**: Biến thể hiếm gặp nhưng có tác động biểu hiện RNA rất thấp, ít có khả năng thay đổi chức năng sinh học.


*Báo cáo được tự động khởi tạo bởi Mô hình AI GenExpressionCancerRNA vào ngày 2026-07-05.*
