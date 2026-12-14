# Kết quả ViHOS Assistant

## 1. Mô hình và tập thử

| Tập | Mô hình | FPR | Micro-F1 ký tự | Nguồn |
|---|---|---:|---:|---|
| ViHOS test | CRF | 51/575 | 0,6500 | Đã chạy lại |
| ViHOS test | ViSoBERT cuối | 54/575 | 0,6791 | Đã chạy lại |
| Challenge 20 | CRF | 10/13 | 0,5026 | Đã chạy lại |
| Challenge 20 | ViSoBERT cuối | 0/13 | 0,7612 | Đã chạy lại |
| Challenge 100 | CRF | 56/60 | 0,3406 | Đã chạy lại |
| Challenge 100 | ViSoBERT cuối | 9/60 | 0,5262 | Đã chạy lại |

1. outputs/history chứa JSON của các lần chạy trước. Chuỗi sản phẩm là hard_negative → hard_negative_v2 → context_balanced → context_final. Hàng đầu không được dùng làm mốc Base thuần. Giai đoạn đầu thiếu nhật ký huấn luyện đầy đủ.
2. outputs/verification chứa số đo chạy lại đầy đủ bằng 10 mô hình TF-IDF, CRF và ViSoBERT cuối trên Windows (kèm JSONL dự đoán từng câu). Cả 10 cấu hình TF-IDF khớp F1, accuracy, precision, recall và ROC-AUC test của JSON gốc (sai khác < 1e-8). Word + Char với LinearSVC đạt F1 test 0,8857. Char với LinearSVC có F1 dev cao nhất. Tệp model_comparison.json giữ các điểm lịch sử.
3. outputs/report_reference.json là các giá trị mục tiêu đã làm tròn dùng cho kiểm định tự động (`--check`). Cả hai cột ViSoBERT cuối và CRF trên ViHOS test, Challenge 20 và Challenge 100 đã được đo lại bằng `eval_challenge_100 --check` với trọng số cuối (`model.safetensors` SHA-256 `4c2d4c11b129...`) và khớp hoàn toàn (`0` sai khác). Trên Challenge 100, ViSoBERT cuối đạt đúng 306 ký tự giao nhau / 331 ký tự chuẩn / 832 ký tự dự đoán và 9/60 câu sạch báo sai.
4. outputs/source_audit.json lưu kiểm tra dữ liệu và mười dự đoán nhóm cung cấp kèm ID. Khi chạy START.cmd, chương trình đối chiếu lại từng vùng này với mô hình trên máy.
5. Mức câu và ký tự có thể khác nhau. Trên ViHOS test, ViSoBERT cuối có recall ký tự cao hơn CRF nhưng FPR cao hơn 0,52 điểm phần trăm. Không suy ra từ Challenge 100 rằng hệ thống giảm báo sai trong mọi ngữ cảnh.

## 2. Đối chứng ba seed

Cố định encoder ViSoBERT gốc và khởi tạo giống nhau cho đầu tuyến tính. Nhánh A tăng số lượt của 159 câu CLEAN lấy từ train, nhánh B tăng bằng 159 câu âm khó. Mỗi nhóm lặp 4 lần. Bản ghi đầy đủ có trong outputs/paired_ablation.json. Hai lần chạy trọn bộ trên cùng CPU cho tệp JSON giống nhau.

| Tập và chỉ số | A trung bình ± SD | B trung bình ± SD |
|---|---:|---:|
| ViHOS test, F1 ký tự | 0,5959 ± 0,0022 | 0,5935 ± 0,0008 |
| ViHOS test, FPR | 20,93% ± 2,53 điểm | 20,93% ± 2,15 điểm |
| Challenge 100, F1 ký tự | 0,3586 ± 0,0080 | 0,4442 ± 0,0056 |
| Challenge 100, FPR | 96,67% ± 0,00 điểm | 71,67% ± 5,77 điểm |

Seed 17, 42 và 73 thay đổi thứ tự mẫu. SD là độ lệch chuẩn mẫu trên ba seed. Đối chứng này chỉ cho biết tác động của thay thế nhóm câu bổ sung khi cố định bộ mã hóa. Hai nhánh khác nhau cả ở tính mới của câu và độ khó. Tác dụng riêng của âm khó đối với checkpoint cuối của chuỗi tinh chỉnh toàn phần chưa được chứng minh.
