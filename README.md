# ViHOS Contextual System — Nhóm 1

**Bản nộp hợp nhất.** Xem [CHAY_DU_AN.md](CHAY_DU_AN.md) để cài và chạy trên Windows.
Mô hình mặc định là ViSoBERT cuối. Bảng [10 cấu hình TF-IDF](outputs/tfidf_benchmark_summary.md)
gồm Word, Character, Word + Character, Logistic Regression, LinearSVC và PyVi.

**Bản bổ sung cuối kỳ: ViHOS Assistant.** Xem [FINAL_HANDOFF.md](FINAL_HANDOFF.md)
để cài Chrome Extension, chạy API, demo, đóng gói và cấu hình máy chủ.
Extension nằm trong `extension/`. Bản online cần triển khai HTTPS riêng; hiện không có URL công khai.

Hệ thống phát hiện và định vị cụm từ thù ghét/xúc phạm trong bình luận tiếng Việt.
Đề tài so sánh TF-IDF, CRF và ViSoBERT; phần cải tiến chính là bổ sung hard negatives
để giảm báo sai khi các từ như “mày”, “tao”, “mẹ”, “chó” xuất hiện trong ngữ cảnh trung tính.

## 1. Môi trường

- Windows 10/11.
- Python 3.12 (khớp môi trường đã kiểm tra).
- Khuyến nghị NVIDIA GPU từ 4 GB VRAM để huấn luyện.
- Web demo vẫn chạy bằng CPU sau khi đã có checkpoint.

Mở PowerShell tại thư mục này và chạy:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1 -TorchBuild cu118
```

Nếu máy không có NVIDIA GPU:

```powershell
.\scripts\setup_windows.ps1 -TorchBuild cpu
```

## 2. Chuẩn bị dữ liệu

Ba file ViHOS chính thức đã nằm trong `data/raw/vihos`. Tạo dữ liệu bổ sung:

```powershell
.\scripts\prepare_data.ps1
```

Lệnh này tạo ba tập riêng biệt. Câu của giảng viên chỉ nằm trong challenge test, không nằm
trong train. Dữ liệu bổ sung là dữ liệu template do nhóm xây dựng và phải được hai thành viên
duyệt nhãn trước khi dùng trong báo cáo chính thức.

## 3. Huấn luyện baseline

```powershell
.\scripts\train_baselines.ps1
```

Kết quả gồm:

- Word TF-IDF + Logistic Regression.
- Character TF-IDF + Logistic Regression.
- Word + Character TF-IDF + Logistic Regression.
- CRF với nhãn BIO.

## 4. Huấn luyện ViSoBERT

Chạy hai thí nghiệm để so sánh công bằng:

```powershell
.\scripts\train_visobert.ps1 -Experiment both -Epochs 3
```

Với GTX 1650 4 GB, cấu hình mặc định là batch 2, gradient accumulation 8, FP16 và
gradient checkpointing. Nếu thiếu VRAM, sửa `--batch-size` thành `1` trong script và tăng
gradient accumulation lên `16`.

Test và challenge test chỉ được dùng để báo cáo cuối cùng, không dùng để chọn mô hình.
Để giảm báo sai có kiểm soát, checkpoint và threshold dùng tiêu chí đã định trước:
`ViHOS dev char-F1 - 0,10 × challenge-dev FPR`.
Hard-negative train được lấy mẫu lặp ba lần; con số này được lưu trong metadata để báo cáo.

## 5. Chạy web

```powershell
.\scripts\run_web.ps1
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000). API Swagger nằm tại
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Web tự nhận diện các mô hình đã huấn luyện. Nút **So sánh tất cả** chạy cùng một câu qua
TF-IDF, CRF, ViSoBERT gốc và ViSoBERT + hard negatives.

Checkpoint mặc định sau thực nghiệm là `models/visobert_context_final/best`.

## 6. Kiểm tra trước khi nộp

```powershell
.\scripts\verify.ps1
```

Chỉ báo cáo số liệu có trong `outputs/model_comparison.json` và các file
`models/*/training_results.json`. Không điền tay hoặc dùng kết quả của lần chạy khác.

## 7. Nguyên tắc khoa học

1. Giữ nguyên split ViHOS.
2. Chọn siêu tham số trên dev, không chọn trên test.
3. Không đưa câu của giảng viên vào train rồi dùng lại để chứng minh.
4. Báo cáo cả test ViHOS và challenge test.
5. TF-IDF là baseline, không được mô tả là mô hình hiểu ngữ nghĩa.
6. Điểm tin cậy của mô hình không phải xác suất chân lý.
7. Web hỗ trợ kiểm duyệt, không tự động kết luận về con người.

## 8. Cấu trúc chính

```text
app/                 FastAPI và giao diện web
src/baselines/       TF-IDF, Logistic Regression, CRF
src/transformer/     ViSoBERT BIO training/inference
src/data/            đọc ViHOS, căn chỉnh span, hard negatives
src/evaluation/      metrics, challenge FPR, bảng so sánh
data/                dữ liệu gốc và dữ liệu bổ sung
models/              trọng số sinh ra sau huấn luyện
outputs/             số liệu tổng hợp dùng cho báo cáo
tests/               kiểm thử dữ liệu, metrics và API
scripts/             các lệnh PowerShell một chạm
```

