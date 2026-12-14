# Chạy và kiểm tra ViHOS Assistant

## 1. Windows

Mở PowerShell ở thư mục có START.cmd. Khi máy đã có dự án gốc ở D:\xlnntn_nhom1_final, có thể nhấp đúp START.cmd. Nếu lưu nguồn ở nơi khác, dùng lệnh dưới đây và sửa giá trị của -Source. Hai tệp CMD chỉ áp dụng chính sách thực thi trong tiến trình chạy tập lệnh của gói.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Source "D:\xlnntn_nhom1_final" -FullTest
```

- Source nhận thư mục dự án hoặc trực tiếp thư mục best. Dùng -PythonExe với đường dẫn python.exe 3.12 nếu máy không có py.
- Lần đầu, scripts/import_final.py sao chép đúng tệp từ models/visobert_context_final/best vào thư mục mới. Đầu vào cần model.safetensors, config.json, vihos_metadata.json, tokenizer_config.json và tokenizer.json hoặc sentencepiece.bpe.model. Mã kiểm tra cấu hình, không chép đè checkpoint khác.
- Nếu có outputs/challenge_100_results.json ở nguồn, chương trình lưu bản sao theo mã băm trong outputs/runs/original. Số đo mới chỉ được tính từ mô hình thực tế.
- Dùng BASELINES.cmd để chỉ chạy các mô hình cơ sở. Mở http://127.0.0.1:8000 sau khi kiểm thử thành công. Dừng bằng Ctrl+C.
- Tùy chọn -CheckOnly kết thúc sau kiểm tra. -FullTest chấm thêm 1.106 câu ViHOS, so sánh 10 điểm TF-IDF và 10 mẫu lỗi khi có checkpoint. Có thể mất vài phút trên CPU.
- Những lần sau, nếu đã kiểm tra và chỉ cần mở web, dùng .\scripts\run_web.ps1 trong PowerShell có quyền chạy script. Có thể gọi trực tiếp .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000.

## 2. Đối chiếu số liệu

Từ môi trường đã cài, chọn từng lệnh tùy mục đích.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.audit_data
.\.venv\Scripts\python.exe -m src.evaluation.check_baselines
.\.venv\Scripts\python.exe -m src.evaluation.eval_challenge_100 --sets challenge_100 challenge_20 vihos_test --check
.\.venv\Scripts\python.exe -m pytest -q
node tests/extension_core.test.cjs
```

(Với Node.js 18 trở lên có thể dùng `node --test tests/extension_core.test.cjs`; Node.js 16 chạy trực tiếp `node tests/extension_core.test.cjs`.)

Thêm --crf-only vào lệnh eval_challenge_100 nếu thiếu ViSoBERT. Mỗi lượt chấm sinh JSON tổng hợp và JSONL từng câu tại outputs/runs/<mã lượt>/. Trường models chứa chỉ số từng mô hình. Khi xuất hiện CHECK FAILED, giữ lại thư mục chạy và đối chiếu SHA-256 dữ liệu, tokenizer, trọng số, ngưỡng, từng span cùng outputs/report_reference.json. Không thay chỉ số chạy thật bằng chỉ số tham chiếu. Chính sách kiểm tra so sánh theo mức làm tròn 4 chữ số. Tiến trình kiểm tra dừng khi có sai khác để tránh nhầm phiên bản. Có thể chạy lại lệnh chấm bỏ --check để chỉ lấy dự đoán.

## 3. Thí nghiệm ba seed

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.paired_ablation
```

Cần thư viện Transformer và mạng để tải uitnlp/visobert lần đầu. Nếu đã tải sẵn đúng phiên bản, thêm --base D:\duong_dan_den_visobert_goc. Dùng snapshot 80164d176be1df83c1c6ded102ae222efa10d6fb gồm config.json, pytorch_model.bin và sentencepiece.bpe.model. Mã kiểm tra SHA-256 của ba tệp. Chạy trên CPU, lưu biểu diễn trong RAM, không cập nhật encoder. Kết quả mới ở outputs/runs/paired_ablation.json. Dùng --out để chọn tệp mới. Bản gốc đối chiếu ở outputs/paired_ablation.json. Chênh lệch nhỏ có thể xuất hiện trên phần cứng khác.

## 4. Huấn luyện lại

Dùng bản sao dự án khi huấn luyện. scripts/train_baselines.ps1 tạo lại TF-IDF và CRF, thay tệp cùng tên tại models/baselines. scripts/train_tfidf_experiments.ps1 chạy riêng mười cấu hình. scripts/train_visobert.ps1 tạo các nhánh mới với cấu hình mặc định, không phục hồi chuỗi lịch sử. Các lần train Transformer mới ghi LR, batch, tích lũy, số bước dự kiến, bước tối ưu và epoch được chọn. Các lệnh train không cần dùng để demo. Cấu hình lịch sử còn thiếu được mô tả tại Bảng 3.

## 5. Chạy trên Linux

Dùng Python 3.12 trong môi trường mới. Với mô hình cơ sở, cài python -m pip install -r requirements.txt -c constraints-runtime.txt. Để dùng Transformer, cài torch==2.7.1 từ chỉ mục CPU của PyTorch và python -m pip install -r requirements-transformer.txt -c constraints-runtime.txt. Sau đó dùng python scripts/import_final.py --source /duong/dan/du/an nếu có checkpoint. Chạy python -m uvicorn app.main:app --host 127.0.0.1 --port 8000.
