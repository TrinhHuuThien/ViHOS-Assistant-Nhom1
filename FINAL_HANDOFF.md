# Kiểm tra trước khi bàn giao

## Gửi mã lên GitHub

Thao tác bên dưới dành cho bản ZIP giải nén vào thư mục mới nằm ngoài mọi repo Git. Thư mục cũ chứa mô hình được giữ nguyên. Cài Git và Python 3.12 trước khi chạy. Không cần khởi tạo một repo rỗng bằng tay.

```powershell
py -3.12 scripts/prepare_git.py
git status --short
git add .
git diff --cached --stat
git ls-files -- models/ data/raw/ .venv/ outputs/runs/
```

Lệnh chuẩn bị tải lịch sử công khai vào thư mục tạm, kiểm tra nhánh main còn ở commit 0a597a9 rồi gắn lịch sử vào bản giải nén. Nếu main đã thay đổi hoặc tìm thấy một repo bao quanh, script dừng để tránh trộn hai phiên bản. Không chạy lại trong một repo đã có .git. Lệnh git ls-files ở trên dự kiến không có kết quả. Xem kỹ danh sách thay đổi, đặc biệt các tệp mới. Chỉ khi đúng bản mong muốn mới thực hiện hai lệnh sau.

```powershell
git commit -m "Validate ViHOS benchmarks, paired ablation and final report"
git push -u origin main
```

Không dùng force push. Quyền ghi phụ thuộc tài khoản GitHub trên máy. Không có bước tự động commit hoặc gửi dữ liệu.

## Gói nộp đủ checkpoint

Chạy START.cmd và đợi kiểm tra thành công. Dừng web bằng Ctrl+C. Sau đó dùng lệnh sau ở thư mục dự án.

```powershell
.\.venv\Scripts\python.exe scripts/package_release.py --full
```

Gói mới nằm trong dist, có hai báo cáo và trọng số riêng của nhóm. Nếu thiếu checkpoint, lệnh --full sẽ báo lỗi. Bỏ --full để tạo gói chỉ kèm mô hình cơ sở. Tránh đưa ZIP lớn vào Git. Tệp log theo từng lần chạy ở outputs/runs tách khỏi gói mặc định. Nếu cần gửi log chạy mới, chọn đúng thư mục được in sau lệnh chấm.

## Docker

Dockerfile dành cho dịch vụ CPU chỉ dùng checkpoint cuối ở cổng 7860. Cần nhập trọng số trước khi build. Bản này chưa kiểm thử chạy container. Không dùng Docker để đối chiếu đầy đủ các mô hình cơ sở.
