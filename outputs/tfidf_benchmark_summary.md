# BẢNG THỐNG KÊ TOÀN BỘ CÁC BIẾN THỂ TF-IDF

> Ngày chạy: Tự động sinh từ thực nghiệm  
> Tập dữ liệu: ViHOS Official Split (Train: 8.844 câu, Dev: 1.106 câu, Test: 1.106 câu)  
> Siêu tham số $C$ được dò tự động trên tập Dev qua lưới $C \in [0.5, 1.0, 2.0]$.

| STT | Mô hình | Bộ phân lớp | Tiền xử lý | Dev F1 (C) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **combined_linearsvc (F1 test cao nhất)** (Combined) | LinearSVC | Mặc định (Âm tiết) | 0.8839 (C=0.5) | 89.24% | 0.9039 | 0.8682 | **0.8857** | 0.9536 |
| 2 | pyvi_combined_linearsvc (Combined) | LinearSVC | PyVi (Tách từ) | 0.8762 (C=0.5) | 88.07% | 0.8904 | 0.8569 | 0.8733 | **0.9554** |
| 3 | char_linearsvc (Char) | LinearSVC | Mặc định (Âm tiết) | 0.8861 (C=1.0) | 87.97% | 0.8902 | 0.8550 | 0.8722 | 0.9494 |
| 4 | pyvi_combined (Combined) | LogReg | PyVi (Tách từ) | 0.8714 (C=2.0) | 87.97% | 0.8980 | 0.8456 | 0.8710 | 0.9531 |
| 5 | word_linearsvc (Word) | LinearSVC | Mặc định (Âm tiết) | 0.8677 (C=1.0) | 87.70% | 0.8776 | 0.8644 | 0.8710 | 0.9411 |
| 6 | combined (Combined) | LogReg | Mặc định (Âm tiết) | 0.8764 (C=2.0) | 87.70% | 0.8942 | 0.8437 | 0.8682 | 0.9501 |
| 7 | char (Char) | LogReg | Mặc định (Âm tiết) | 0.8651 (C=2.0) | 86.80% | 0.8889 | 0.8286 | 0.8577 | 0.9434 |
| 8 | pyvi_word_linearsvc (Word) | LinearSVC | PyVi (Tách từ) | 0.8601 (C=0.5) | 86.35% | 0.8711 | 0.8399 | 0.8552 | 0.9324 |
| 9 | word (Word) | LogReg | Mặc định (Âm tiết) | 0.8580 (C=2.0) | 85.99% | 0.8686 | 0.8343 | 0.8511 | 0.9356 |
| 10 | pyvi_word (Word) | LogReg | PyVi (Tách từ) | 0.8449 (C=2.0) | 85.44% | 0.8685 | 0.8211 | 0.8441 | 0.9275 |

## Phân tích kết quả thực nghiệm:
1. **Ảnh hưởng của thuật toán phân loại (LinearSVC vs Logistic Regression)**:
   - Đối chiếu từng cặp cùng đặc trưng và cùng cách tiền xử lý. Điểm LinearSVC dùng cho ROC-AUC là decision score.
2. **Ảnh hưởng của tiền xử lý tách từ tiếng Việt (PyVi)**:
   - PyVi là biến thể tiền xử lý. Trong cấu hình kết hợp, PyVi cũng thay đổi đầu vào char_wb.
3. **Mô hình xuất sắc nhất (Best Baseline)**:
   - F1 test cao nhất: **`combined_linearsvc`** (0.8857).
   - ROC-AUC test cao nhất: **`pyvi_combined_linearsvc`** (0.9554).
   - F1 dev cao nhất: **`char_linearsvc`** (0.8861).
