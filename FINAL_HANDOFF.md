# ViHOS Assistant — hướng dẫn bản cuối kỳ

## Sản phẩm và phạm vi

Chrome Extension phân tích đoạn bình luận được bôi đen; FastAPI dùng ViSoBERT
để gán nhãn BIO rồi khôi phục vị trí ký tự. Web hiện có phục vụ thử và so sánh.
Không cần tạo tài khoản hoặc đăng bình luận lên một diễn đàn mới.
Extension không tự quét trang, không lấy cookie, không thu thập lịch sử duyệt web.
Chỉ gửi phần văn bản người dùng yêu cầu phân tích đến địa chỉ API đã cấu hình.

## Chạy trên máy nhóm / máy thầy

Giải nén hoàn toàn. Khuyến nghị Python 3.12 (môi trường đã kiểm tra).
Lần đầu mở PowerShell tại thư mục project:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1 -TorchBuild cpu
.\scripts\run_web.ps1
```

Máy đã có `.venv` chỉ chạy lệnh cuối. Giữ terminal mở.
Web: http://127.0.0.1:8000 ; tài liệu API: http://127.0.0.1:8000/docs .
Không cần huấn luyện lại. Cần checkpoint `models/visobert_context_final/best`.

## Cài extension

1. Chrome: nhập `chrome://extensions` (Edge: `edge://extensions`).
2. Bật Developer mode, chọn Load unpacked / Tải tiện ích đã giải nén.
3. Chọn thư mục `extension` có `manifest.json`.
4. Ghim ViHOS Assistant. Mở biểu tượng → Kết nối máy chủ → Kiểm tra kết nối.
5. Mở trang web có bình luận, bôi đen TOÀN CÂU → chuột phải → Phân tích bằng ViHOS.
6. Tab kết quả mở tự động, tô màu các span HOS. Không thay đổi trang gốc.

Lần đầu gọi API có thể chậm do nạp mô hình. Timeout 120 giây.
Khi sửa code extension, nhấn Reload trong trang quản lý extension.
Chrome chặn một số trang nội bộ; có thể thử trên trang báo hoặc trang HTML bình thường.

## Chia sẻ cho bạn cùng lớp

- Bản local: bạn nhận cần cài môi trường và chạy server theo hướng dẫn trên.
- Bản online: nhóm cần triển khai API HTTPS trước, điền địa chỉ gốc vào mục Kết nối
  máy chủ rồi Lưu địa chỉ và chấp thuận quyền truy cập đúng miền. Sau đó người nhận
  chỉ cần cài extension, không cần Python hoặc checkpoint.
- Hiện chưa có địa chỉ API công khai. Không gửi `127.0.0.1` như một link dùng chung.
- Không tự động chuyển từ online sang local để tránh gửi nội dung sang máy chủ khác ngoài ý muốn.

## Triển khai máy chủ (cấu hình chuẩn bị, cần chạy thử trên hosting)

Docker dùng CPU, một worker để tránh nạp nhiều bản mô hình. Máy chủ cần đủ RAM cho
Python, PyTorch và checkpoint; đo thực tế trước khi chọn gói. Có thể dựng thử:

```powershell
docker build -t vihos-assistant .
docker run --rm -p 7860:7860 vihos-assistant
```

Mở http://127.0.0.1:7860 . Docker chỉ đưa checkpoint cuối lên, không chứa baseline;
chức năng so sánh đầy đủ sử dụng bản local. Khi publish cần HTTPS qua nền tảng hosting,
giới hạn lưu lượng/request ở gateway và không ghi log nguyên văn bình luận.
Tính sẵn sàng online và nhiều người dùng đồng thời phải kiểm tra trên máy chủ thật.
Extension gọi API từ origin riêng có host permission; không cần mở CORS `*` cho toàn Internet.

## Demo 5 phút

1. Chạy server trước, kiểm tra kết nối và phân tích thử một câu để nạp mô hình.
2. Nói bài toán: vừa nhận diện nội dung xúc phạm vừa chỉ vị trí cụm từ.
3. Trên một website, bôi đen bình luận rồi mở Phân tích bằng ViHOS.
4. Đối chứng: “Mày có mang tiền không cho tao vay với” và “Con chó nhà mày dễ thương thật.”
5. Câu xúc phạm: “Mày đúng là đồ ngu.”; trình bày cả lỗi chọn thừa đại từ nếu xuất hiện.
6. Mở web so sánh Word TF-IDF, Char TF-IDF, kết hợp, CRF và ViSoBERT.
7. Nêu kết quả thực nghiệm từ EXPERIMENT_RESULTS.md, phân biệt sentence F1 và char-F1.

## Kiểm thử trước khi nộp

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node --test tests/extension_core.test.cjs
```

Node chỉ dùng kiểm thử JS, không cần để sử dụng sản phẩm.
Thử thực tế thêm: emoji trước cụm xúc phạm; HTML như `<script>` phải là chữ;
server tắt phải báo mất kết nối; đoạn >2.000 ký tự phải bị chặn;
đoạn vượt max_length token phải hiện cảnh báo chưa phân tích phần cuối.
Các câu demo là ca kiểm tra hồi quy, không phải tập test độc lập để chứng minh tổng quát.

## Nội dung báo cáo cuối kỳ

1. Bài toán, người sử dụng, đầu vào/đầu ra và phạm vi nhãn ViHOS.
2. ViHOS train/dev/test; quy tắc gán span; dữ liệu bổ sung và kiểm soát rò rỉ.
3. Word TF-IDF, Char TF-IDF và nối vector song song → Logistic Regression.
4. CRF-BIO, ViSoBERT token classification, ánh xạ token về ký tự.
5. Giả thuyết hard negatives; trình tự fine-tuning và cấu hình tái lập.
6. Precision/Recall/F1 mức câu và mức ký tự, FPR; kết quả lấy từ JSON thật.
7. Phân tích lỗi, câu trung tính có từ nhạy cảm, giới hạn dữ liệu và đoạn dài.
8. Kiến trúc extension → FastAPI → mô hình; yêu cầu và ca kiểm thử.
9. Hướng dẫn triển khai và bằng chứng chạy thực tế; kết luận trong phạm vi dữ liệu.

Không suy ra nguyên nhân cải thiện chỉ từ các checkpoint huấn luyện tuần tự:
muốn gọi là ablation phải kiểm soát seed, dữ liệu, số bước và ngưỡng trên dev.
Challenge 20 câu quá nhỏ để khẳng định hết báo sai. Mô hình có thể sai, score chưa
được hiệu chỉnh thành xác suất đúng. Phần cuối đoạn dài không được tự suy diễn CLEAN.

## Đóng gói

```powershell
.\scripts\package_final.ps1
```

ZIP nằm trong `dist`, chứa code/data/checkpoint cuối và baseline, không chứa `.venv`,
cache tải model hoặc checkpoint thử nghiệm. Upload ZIP lên Drive, chia sẻ link qua Zalo.
Đối chiếu giấy phép/phạm vi chia sẻ của dữ liệu trước khi công khai toàn bộ source.
