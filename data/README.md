# Dữ liệu

- `raw/vihos`: bản sao nguyên trạng của ba split chính thức ViHOS.
- `hard_negatives/train.csv`: câu sạch có đại từ/từ nhạy cảm, dùng bổ sung vào train.
- `hard_negatives/dev.csv`: tập thử thách phát triển; không đưa vào train.
- `hard_negatives/test.csv`: tập thử thách cuối cùng; có câu của giảng viên và không dùng chọn mô hình.

Các mẫu hard-negative hiện được tạo có kiểm soát từ `src/data/build_hard_negatives.py`.
Đây là dữ liệu bổ sung do nhóm xây dựng, không được mô tả là dữ liệu ViHOS gốc hoặc dữ liệu
thu thập tự nhiên. Trước khi nộp chính thức, hai thành viên phải duyệt nhãn thủ công và ghi lại
người duyệt trong báo cáo.

