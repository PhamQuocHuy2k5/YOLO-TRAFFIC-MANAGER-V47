# YOLO Traffic Manager V14.0 – Modern UI Pro

Bản V14.0 tập trung hoàn thiện **giao diện hiện đại, khung nhận diện lớn và trải nghiệm demo chuyên nghiệp**, đồng thời giữ nguyên pipeline AI/ANPR/Lane ổn định từ V13.1.

## Nâng cấp giao diện
- Sidebar trái thu gọn còn 124 px; tên menu rút gọn nhưng vẫn dễ dùng.
- Khu vực Kết quả nhận diện được ưu tiên tỷ lệ cột 13:1 so với bảng điều khiển.
- Bảng điều khiển phải thu gọn còn khoảng 202 px.
- Header, toolbar, padding quanh preview được giảm để ảnh/video chiếm nhiều diện tích hơn.
- Nút **Tập trung** hoặc phím **F11** ẩn menu trái trong lúc nhận diện; bảng điều khiển vẫn hiện đầy đủ.
- Khi bắt đầu nhận diện, chế độ tập trung tự bật theo cấu hình.
- Khi chuyển sang Trang chủ/Lịch sử/Thống kê/Cài đặt/Giới thiệu, menu tự hiện lại.
- Nút **Xem lớn** vẫn mở cửa sổ preview riêng cho demo/máy chiếu.

## AI
Giữ nguyên V13: YOLO11, ANPR Việt Nam, ràng buộc biển số theo loại xe, unique plate owner, voting nhiều frame, nhận diện làn/vạch đường và video realtime.

## Chạy
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python quality_check.py
python main.py
```


## V14.0 – Modern UI Pro
- Tinh chỉnh toàn bộ màu sắc, khoảng cách, typography và trạng thái điều khiển theo phong cách dashboard hiện đại.
- Sidebar gọn hơn để ưu tiên khung nhận diện.
- Trung tâm AI bên phải rõ ràng hơn, vẫn hiển thị đầy đủ ANPR/Lane/SQL.
- Loại bỏ ghi chú “không cần train” khỏi giao diện người dùng.
- Giữ nguyên pipeline nhận diện V13.1 để tránh ảnh hưởng độ chính xác và realtime.

## Bản vá giao diện kết quả

Panel **KẾT QUẢ NHẬN DIỆN** đã được mở rộng để dễ đọc khi demo: panel phải rộng 320 px, khung kết quả cao hơn và có nút **Kết quả lớn** để mở cửa sổ riêng cập nhật realtime. Pipeline AI không thay đổi.
