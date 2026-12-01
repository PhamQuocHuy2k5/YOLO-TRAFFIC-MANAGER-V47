# CÀI ĐẶT VÀ CHẠY YOLO TRAFFIC MANAGER – FINAL DEMO

**Dành cho Windows 11, Python 3.11, RAM 16 GB, GPU NVIDIA tùy chọn. KHÔNG cần train.**

## Làm đúng một lần

1. Giải nén ZIP vào thư mục mới, ví dụ `D:\XLA\YOLO_HP_FINAL`. **Không** đè trực tiếp lên bản đang chạy. Nên giữ ít nhất 15 GB trống và kết nối Internet cho lần cài đầu (PyTorch, EasyOCR và weights có thể cần tải).
2. Nhấp đúp **`BAT_DAU_1_LAN.cmd`**. Không cần nhập đường dẫn V46 hoặc V47 cũ. Script luôn chạy tương đối theo thư mục chứa chính nó, có hỗ trợ đường dẫn có dấu tiếng Việt/OneDrive.
3. Chương trình sẽ: (a) tìm model cũ trong thư mục dự án lân cận nhưng không ghi đè; (b) tạo `.venv` Python 3.11 nếu thiếu; (c) cài thư viện; (d) thử tải model COCO, biển số Việt Nam và mũ bảo hiểm, kiểm tra hai SHA-256 công bố; (e) kiểm thử logic Python; (f) ghi báo cáo CUDA, model, kết nối SQL đọc-only; (g) chạy giao diện.
4. Lần tải đầu có thể lâu vì PyTorch/EasyOCR cần Internet. Nếu báo thiếu thư viện hoặc lỗi tải, ghi lại **phần `[FAILED]` đầu tiên** thay vì chạy lại nhiều lần; bộ cài giữ mọi file đã có.

Nếu Windows chặn file `.cmd`, mở PowerShell ở thư mục có `main.py` và dán:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\TU_DONG_KIEM_TRA_VA_CHAY.ps1" -TryRecoverModels -InstallVerifiedModels -ReadOnlySqlProbe
```

## Những file để kiểm tra sau khi chạy

- `outputs/MODEL_INSTALL_MANIFEST.json`: model nào tải thành công, nguồn và checksum.
- `outputs/MODEL_SMOKE.json`: model nào nạp và chạy được với **ảnh trống nhân tạo** (không phải kiểm tra accuracy).
- `outputs/FINAL_PREFLIGHT.json`: kiểm tra CUDA/Python/SQL và trạng thái tồn tại của model.

## Lưu ý SQL Server

SQL Server là tùy chọn với việc demo nhận diện. Tệp `config.ini` có nhóm `[sqlserver]`; đặt `server` thành tên instance thực sự trên máy, ví dụ `LAPTOP-FGT2G759\SQLEXPRESS`, `database` đúng với cơ sở dữ liệu hiện có. Lệnh `--sql` chỉ kết nối và **`SELECT 1`**; không tạo bảng, sửa dữ liệu hoặc khởi tạo DB. Nếu thiếu **Microsoft ODBC Driver 17/18 for SQL Server** hoặc SQL Server không chạy, báo cáo sẽ ghi **not_connected** và bạn vẫn có thể thử AI trong GUI nếu phần mềm không yêu cầu lưu SQL cho thao tác đó.

## Chế độ demo khuyến nghị

- **Ảnh tĩnh nhiều xe trước**: ưu tiên ảnh rõ, biển số đủ số pixel. Chọn ảnh khác góc, biển 1 dòng/2 dòng, nền trắng/vàng/xanh để kiểm chứng (không dùng thông tin nhận dạng thật để công khai trái phép).
- **Video**: dùng video ngắn có quyền sử dụng, tốc độ xe không quá cao, vạch đếm tự đặt theo camera. Theo dõi FPS và số track ổn định.
- **Mũ**: nếu chỉ có model 2 lớp, đọc kết quả “Nghi có mũ”; KHÔNG nói AI phân biệt chính xác nón che nắng.
- **Điện thoại**: chỉ có module phần mềm, chưa có checkpoint phù hợp. **Không dùng để demo như một tính năng đã hoạt động.**
- **Biển số mờ nặng**: phần mềm phải được phép từ chối đọc, không tự đoán ký tự để trông chính xác.

## Kiểm tra trước khi mang đi bảo vệ

Trong PowerShell tại thư mục dự án:

```powershell
.\.venv\Scripts\python.exe -m tools.preflight_runtime --sql
.\.venv\Scripts\python.exe -m unittest discover -p 'test_*.py' -q
```

Một lần kiểm thử trên **máy của bạn** là bắt buộc để xác nhận phiên bản torch có hỗ trợ CUDA, các model tải thành công, phần mềm mở GUI, SQL thật và chất lượng nhận diện. Kết quả kiểm thử trên Linux từ nơi đóng gói không thay thế được bước này.

## Khôi phục và dữ liệu

Bộ ZIP này được giải nén vào thư mục **riêng**. Script không xóa hay ghi đè checkpoint cũ. Nếu có lỗi, xóa thư mục giải nén mới là có thể quay về V47/V46 gốc; dữ liệu của bản cũ chưa bị thay đổi. Đừng chép `config.ini` có mật khẩu SQL lên GitHub.
