# Hướng dẫn tích hợp model `visobert_context_final` để phát hiện bình luận xúc phạm trên YouTube

Tài liệu này mô tả kiến trúc, thành phần đã triển khai và cách chạy hệ thống phát hiện, gắn nhãn cảnh báo và đánh dấu cụm từ thù ghét/xúc phạm tiếng Việt trên YouTube bằng mô hình `visobert_context_final` (dự án **ViHOS Assistant**).

---

## 1. Phạm vi & Nguyên tắc hoạt động

- **Chỉ phát hiện và cảnh báo hỗ trợ người đọc**: Chrome Extension đọc nội dung bình luận đang hiển thị trên `youtube.com` / `studio.youtube.com`, gửi theo lô về FastAPI backend để chấm điểm, sau đó gắn nhãn cảnh báo kèm nút **Xem cụm từ** (`spans`) ngay dưới bình luận (không làm mờ hay che nội dung bình luận).
- **Không tự động xóa bình luận hay thao tác tài khoản**: Mọi chức năng xóa/ẩn hàng loạt đã được loại bỏ để giữ hệ thống an toàn, nhẹ và đúng mục tiêu hỗ trợ người đọc.

---

## 2. Thông số & Giới hạn của `visobert_context_final`

Dựa trên cấu hình hiện tại trong `models/visobert_context_final/best/vihos_metadata.json`, `src/transformer/inference.py`, `app/schemas.py` và `EXPERIMENT_RESULTS.md`:

- **Ngưỡng kích hoạt mặc định (`threshold`)**: `0.3` (tính theo điểm HOS của từng token: `1 - P(O)`).
- **Độ dài tối đa (`max_length`)**: `96` token (bao gồm token đặc biệt). Bình luận dài hơn sẽ bị cắt phần đuôi (`truncated: true`).
- **Giới hạn độ dài đầu vào API (`CommentRequest` / `BatchPredictRequest`)**: `1` đến `2.000` ký tự, không chấp nhận chuỗi chỉ có khoảng trắng.
- **Quy ước vị trí cụm từ (`spans`)**: `[start, end)` đếm theo **Unicode code point** trong Python (trong JavaScript tách bằng `Array.from(text)` ở hàm `textSegments` trong `extension/core.js`).
- **Chỉ số kiểm định thực nghiệm (`EXPERIMENT_RESULTS.md`)**:
  - **ViHOS test**: Micro-F1 ký tự `0,6791`, tỉ lệ báo nhầm câu sạch (FPR) `54/575` (~9,4%).
  - **Challenge 20**: Micro-F1 ký tự `0,7612`, FPR `0/13`.
  - **Challenge 100**: Micro-F1 ký tự `0,5262`, FPR `9/60` (15%).

---

## 3. Điều kiện tiên quyết: Khởi chạy Backend ViHOS

Model `visobert_context_final` có trọng số `model.safetensors` (~388 MB) nên cần chạy qua backend FastAPI trên máy cục bộ hoặc server riêng, không nhúng trực tiếp vào Chrome Extension.

1. **Cài Python 3.12 (64-bit)** (kèm `py` launcher) — bắt buộc theo `scripts/setup_windows.ps1` và `constraints-runtime.txt` (`torch==2.7.1`, `transformers==4.57.6`).
2. **Thiết lập môi trường `.venv` lần đầu** tại thư mục gốc dự án:
   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
   ```
3. **Những lần sau, bật nhanh API server**:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
4. **Kiểm tra API sẵn sàng**:
   Mở `http://127.0.0.1:8000/api/health` — kết quả phải có `"visobert_context_final"` trong `available_models`.

---

## 4. Kiến trúc hệ thống

```text
[YouTube Web / Studio DOM]
   │  (IntersectionObserver + MutationObserver bắt comment mới)
   ▼
[extension/content_youtube.js] ──(chrome.runtime.sendMessage)──▶ [extension/service-worker.js]
   ▲                                                                          │
   │                                                        POST /api/predict-batch (localhost:8000)
   │                                                                          ▼
   └────── Gắn nhãn cảnh báo & tô cụm từ ◀────────────── [FastAPI + visobert_context_final]
```

Toàn bộ lời gọi API đều đi qua `extension/service-worker.js` (với `host_permissions` cho `127.0.0.1` và `localhost`) để tránh bị chính sách Mixed Content / CSP trên trang `https://www.youtube.com` chặn.

---

## 5. Phần Backend (`app/` & `src/transformer/inference.py`)

- `app/schemas.py`: `BatchPredictRequest` (`texts`: 1–32 câu, mỗi câu 1–2.000 ký tự, không rỗng).
- `src/transformer/inference.py`: `ViSoBERTPredictor.predict_batch()` dùng chung logic giải mã `_decode_item()` với `predict()`, chạy PyTorch batch padding/truncation ở `max_length = 96`.
- `app/model_service.py`: `ModelService.predict_batch()` kèm LRU cache trong RAM (`DEFAULT_CACHE_SIZE = 2048`) theo cặp `(model_name, text)`.
- `app/main.py`: endpoint `POST /api/predict-batch`.

---

## 6. Phần Chrome Extension (`extension/`)

- `extension/manifest.json` (v1.1.0): khai báo `content_scripts` cho `https://www.youtube.com/*` và `https://studio.youtube.com/*` nạp `core.js`, `content_youtube.js`, `content_youtube.css` (quyền `storage`).
- `extension/core.js`: cung cấp `apiBase()`, `textSegments()`, `normalizeCommentText()`, `clampThreshold()` và `classifyHosSeverity()` (`clean` / `warn` / `high`).
- `extension/service-worker.js`: lắng nghe `VIHOS_PREDICT_BATCH`, tự kiểm tra `/api/health` để ưu tiên `visobert_context_final` (dự phòng sang `crf_bio` nếu chưa có ViSoBERT), rồi gọi `POST /api/predict-batch`.
- `extension/content_youtube.js` & `extension/content_youtube.css`:
  - Theo dõi các bình luận trên YouTube Watch & YouTube Studio (`ytd-comment-thread-renderer #content-text`, `ytd-comment-view-model #content-text`, `ytcp-comment-thread #content-text`, `ytcp-comment #content-text`, `#comment-text`).
  - Dùng `IntersectionObserver` + `MutationObserver` + `yt-navigate-finish` để gom tối đa 12 bình luận/lô mỗi 250 ms.
  - Gắn thanh trạng thái `.vihos-yt-bar` và hộp xem cụm từ `.vihos-yt-preview` ngay dưới bình luận bị phát hiện (giữ nguyên văn bản bình luận, không làm mờ):
    - Điểm `>= ytHighThreshold` (mặc định `0.70`): hiển thị nhãn đỏ **"ViHOS: Nghi ngờ xúc phạm"** kèm nút **"Xem cụm từ"**.
    - Điểm `0.30 – < ngưỡng`: hiển thị nhãn vàng **"ViHOS: Cảnh báo nhẹ"** kèm nút **"Xem cụm từ"**.
- `extension/panel.html` & `extension/panel.js`: popup cấu hình kết nối API, bật/tắt tự động phát hiện trên YouTube (`ytAutoFilter`) và thanh kéo ngưỡng cảnh báo (`0.30` – `0.95`).

### Cách nạp Extension lên Chrome
1. Bật backend FastAPI ở `http://127.0.0.1:8000` (xem Mục 3).
2. Mở `chrome://extensions` -> bật **Developer mode** -> **Load unpacked** -> chọn thư mục `extension/`.
3. Mở một video YouTube tiếng Việt hoặc YouTube Studio để xem kết quả phát hiện tự động.

---

## 7. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q
node --test tests/extension_core.test.cjs
```
