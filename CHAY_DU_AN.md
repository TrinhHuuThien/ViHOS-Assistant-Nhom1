# Chạy ViHOS Assistant trên Windows

## Cài lần đầu

Cài Python 3.12 64-bit. Mở PowerShell tại thư mục project. Các lệnh sau dùng CPU,
không yêu cầu GPU. Lần cài đầu cần Internet để tải thư viện.

```powershell
Set-Location -LiteralPath 'D:\xlnntn_nhom1_final'
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1 -TorchBuild cpu
.\scripts\run_web.ps1
```

Nếu không có lệnh `py`, truyền đường dẫn Python 3.12 bằng `-PythonExe`.
Những lần sau chỉ chạy `run_web.ps1`. Giữ terminal mở. Truy cập
http://127.0.0.1:8000 để dùng web và http://127.0.0.1:8000/docs để xem API.
Mở web, phân tích thử một câu để nạp ViSoBERT trước khi trình bày.

## Demo

1. Chọn `visobert_context_final` và thử “Mày có mang tiền không cho tao vay với”.
2. Thử một câu có cụm xúc phạm, đọc kết quả mức câu và span tô màu.
3. Bấm So sánh để kiểm tra 10 cấu hình TF-IDF, CRF và ViSoBERT. TF-IDF chỉ trả nhãn mức câu.
4. Mở `chrome://extensions`, bật Developer mode, chọn **Load unpacked** và chọn thư mục
   `extension` trong project. Trên trang web thường, bôi đen cả câu rồi chuột phải
   **Phân tích bằng ViHOS**. Extension dùng API local đã chạy ở bước trên.

API nhận tối đa 2.000 ký tự. Khi quá 96 token, ViSoBERT xử lý phần đầu và hiển thị
cảnh báo. Điểm mô hình chỉ hỗ trợ xem xét nội dung. URL localhost chỉ dùng trên máy
đang chạy backend. Folder gồm checkpoint đã huấn luyện nên phần demo không cần train.

## Kiểm thử và tái lập

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node --test tests/extension_core.test.cjs
.\scripts\train_tfidf_experiments.ps1
```

Node.js 20 trở lên chỉ dùng kiểm thử extension. Lệnh cuối ghi lại 10 model TF-IDF và các bảng số liệu.
Chọn C trên dev, rồi đọc kết quả test theo từng chỉ số. Model ViSoBERT giữ nguyên
checkpoint cuối. Các checkpoint trung gian có thể vắng trong bản nộp.

Để chạy cả các ca dự đoán bằng checkpoint, đặt `$env:VIHOS_TEST_WEIGHTS='1'`
trước lệnh pytest. Bỏ biến bằng `Remove-Item Env:VIHOS_TEST_WEIGHTS` khi chạy xong.

## Phạm vi kiểm thử của bản hợp nhất

- Huấn luyện lại cả 10 cấu hình TF-IDF. F1 và ROC-AUC test khớp các giá trị trong JSON do Lương gửi.
- 12 ca kiểm thử Python, gồm API, dữ liệu rỗng, lỗi cấu hình checkpoint, dự đoán bằng trọng số thật, offset emoji, đoạn bị cắt và so sánh 12 mô hình.
- 3 ca kiểm thử JavaScript. Web chạy trên Chrome với API thật. Extension được nạp trong Chromium thử nghiệm, kiểm tra tab kết quả, kết nối và báo mất API. Menu chuột phải kiểm tra qua mô phỏng sự kiện trong test JavaScript.
- Docker và máy chủ công khai chưa được nghiệm thu. Demo sử dụng backend local.

Để tạo ZIP sạch, chạy `.\scripts\package_final.ps1`. ZIP chứa checkpoint cuối,
10 model TF-IDF, CRF, dữ liệu và hướng dẫn. Môi trường Python được tạo lại trên máy nhận.
