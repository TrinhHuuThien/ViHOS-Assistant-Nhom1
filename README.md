# ViHOS Assistant · Nhóm 01, N05

Trịnh Hữu Thiện và Trần Đức Lương — học phần Xử lý ngôn ngữ tự nhiên, Đại học Giao thông Vận tải.

Ứng dụng phát hiện và đánh dấu vùng ngôn ngữ thù ghét hoặc xúc phạm trong bình luận tiếng Việt. Gồm web, API FastAPI, tiện ích Chrome, 10 cấu hình TF-IDF, CRF và bộ nạp ViSoBERT. Mỗi khoảng ký tự dùng quy ước [start, end), tính theo Unicode code point.

## Chạy sau khi tải ZIP

Giải nén vào **thư mục mới** trên Windows, giữ thư mục gốc chứa checkpoint. Cài Python 3.12 64-bit kèm lệnh py. Lần đầu cần mạng để cài thư viện. Node.js 16 trở lên chỉ dùng cho kiểm thử JavaScript.

| Lựa chọn | Tác dụng |
|---|---|
| START.cmd | Nhập checkpoint cuối từ D:\xlnntn_nhom1_final nếu chưa có, kiểm tra cả 12 mô hình và đối chiếu số liệu trước khi chạy web. |
| BASELINES.cmd | Chạy 10 mô hình TF-IDF và CRF có trong ZIP, không cần PyTorch hoặc checkpoint cuối. |
| [CHAY_DU_AN.md](CHAY_DU_AN.md) | Chọn thư mục checkpoint khác, chạy từng bước và xử lý khi có chỉ số lệch. |
| [FINAL_HANDOFF.md](FINAL_HANDOFF.md) | Chuẩn bị Git, tạo gói nộp đủ trọng số và kiểm tra nội dung. |

Mở [web](http://127.0.0.1:8000) hoặc [API](http://127.0.0.1:8000/docs) sau khi Uvicorn báo khởi động xong. Tại `chrome://extensions` bật Developer mode, chọn Load unpacked và trỏ tới thư mục `extension`. Tiện ích tự động quét bình luận trên YouTube / YouTube Studio theo lô (`POST /api/predict-batch`, kèm LRU cache — xem [filter_comment_yt.md](filter_comment_yt.md)), gắn thanh cảnh báo bên dưới và cho phép bấm “Xem cụm từ” để kiểm tra vùng bị đánh dấu mà không ẩn hay xóa bình luận gốc. Nếu thiếu ViSoBERT, tiện ích tự chuyển sang CRF. API gọi đích danh mô hình thiếu sẽ trả 503.

## Kết quả và tái lập

- [Tài liệu tiện ích YouTube](filter_comment_yt.md) mô tả luồng quét bình luận, `POST /api/predict-batch`, LRU cache và phân tầng ngưỡng hiển thị.
- [Kết quả và nguồn](EXPERIMENT_RESULTS.md) phân biệt chỉ số nhóm đã cung cấp với các lượt chạy lại.
- [Dữ liệu](data/README.md) nêu số mẫu, cách chia và giới hạn độc lập.
- [Log đối chứng](outputs/paired_ablation.json) gồm ba cặp seed. Dùng lệnh trong CHAY_DU_AN.md để tính lại.
- [Mã nguồn cơ sở](https://github.com/TrinhHuuThien/ViHOS-Assistant-Nhom1) ở commit 0a597a9. Tệp ZIP chạy cục bộ có cả dữ liệu ViHOS và trọng số mô hình cơ sở. Git bỏ qua models, data/raw, môi trường Python và kết quả cục bộ. Sau khi clone Git riêng, phục hồi hai thư mục từ ZIP trước khi chạy. Không nạp tệp joblib không rõ nguồn.

Điểm HOS cao nhất là điểm token. API giới hạn 2.000 ký tự và ViSoBERT cuối chỉ đọc 96 token kể cả token đặc biệt. Khi có cảnh báo cắt, hãy chọn đoạn ngắn hơn. Hệ thống hỗ trợ người đọc, không tự động xử lý tài khoản hoặc xóa bình luận.
