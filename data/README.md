# Phạm vi dữ liệu

- ViHOS nằm tại raw/vihos trong ZIP, kèm LICENSE_VIHOS.txt và ba tập train, dev, test. Nguồn https://github.com/phusroyal/ViHOS. Phân bố lần lượt là 8.844, 1.106, 1.106 câu. Giữ nguyên văn bản khi tính offset.
- hard_negatives/train.csv có 159 câu CLEAN. dev.csv có 10 CLEAN và 5 HOS, dùng chọn ngưỡng trong chuỗi cũ. test.csv là Challenge 20, có 13 CLEAN và 7 HOS, trong đó có câu hồi quy đã biết. Ba tệp này có thể tạo bằng src/data/build_hard_negatives.py.
- hard_negatives/challenge_100.csv có 60 CLEAN và 40 HOS. Theo mô tả của nhóm, tập này được biên soạn riêng sau khi phát triển mô hình sản phẩm. Mã không dùng tập 100 để train hay chọn ngưỡng. Không thể xác nhận lịch sử biên soạn chỉ từ CSV. Tập chưa có đánh giá đồng thuận độc lập.
- Chạy python -m src.evaluation.audit_data để đối chiếu chỉ số, ID, SHA-256 và trùng nguyên câu sau chuẩn hóa. Phép kiểm tra không phát hiện được câu khác chữ nhưng cùng ý.
