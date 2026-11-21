# Kết quả thực nghiệm đã chạy

Ngày chốt: 10/11/2026. Seed 42. ViHOS giữ nguyên train/dev/test. Số liệu được sinh
từ JSON trong `models/` và `outputs/`, không điền tay.

## Baseline mức câu

Bản hợp nhất thêm LinearSVC và PyVi. Xem toàn bộ bảng kết quả được sinh từ
[JSON thực nghiệm](models/baselines/tfidf_results.json) tại
[bảng so sánh 10 cấu hình](outputs/tfidf_benchmark_summary.md). ViSoBERT và CRF
được đánh giá riêng ở mức ký tự.

| Mô hình | Test F1 | ROC-AUC |
|---|---:|---:|
| Word TF-IDF + Logistic Regression | 0,8511 | 0,9356 |
| Character TF-IDF + Logistic Regression | 0,8577 | 0,9434 |
| Word + Character TF-IDF + Logistic Regression | **0,8682** | **0,9501** |

## Định vị span

| Mô hình | ViHOS test char-F1 | Challenge FPR |
|---|---:|---:|
| CRF BIO | 0,6500 | — |
| ViSoBERT checkpoint đầu | 0,6732 | 46,15% |
| ViSoBERT + hard-negative v2 | 0,6785 | 38,46% |
| ViSoBERT context final | **0,6791** | **0,00%** |

Mô hình cuối dùng `max_length=96`; chỉ 27/8.844 câu train dài hơn 96 token.
Challenge test có 20 câu (13 CLEAN, 7 HOS), là tập nhỏ do nhóm xây dựng nên không
thay thế test ViHOS chính thức.

## Kiểm tra đối chứng

- `Mày có mang tiền không cho tao vay với` → CLEAN, không span.
- `Con chó nhà mày dễ thương thật.` → CLEAN, không span.
- `Đừng nói chuyện kiểu mất dạy như vậy.` → HOS, span `mất dạy`.
- `Mày đúng là đồ ngu.` → HOS; phát hiện `đồ ngu` nhưng còn chọn thừa `Mày`.

## Giới hạn phải báo cáo

1. Mô hình học biểu diễn ngữ cảnh, không hiểu như con người.
2. Challenge test nhỏ và có dữ liệu template; cần mở rộng bằng dữ liệu gán nhãn thủ công.
3. Vẫn còn lỗi biên span và chọn thừa đại từ trong một số câu xúc phạm.
4. Điểm tin cậy không phải xác suất chân lý; hệ thống chỉ hỗ trợ kiểm duyệt.

Nguồn máy đọc được: `outputs/model_comparison.json`, `models/baselines/*_results.json`
và `models/visobert_context_final/training_results.json`.
