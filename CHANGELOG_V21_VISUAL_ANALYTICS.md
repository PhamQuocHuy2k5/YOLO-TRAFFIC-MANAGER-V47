# V21 – Logo, độ tương phản và thống kê chuyên sâu (không train)

Nguồn: `YOLO_Traffic_V20_Dark_Nhom2_XuLyAnh.zip`.

## Thay đổi
- Tạo logo hình phương tiện có khung nhận diện, dùng chung cho biểu tượng cửa sổ và sidebar (`assets/yolo_traffic_logo.png`).
- Chỉnh bộ nhận diện thành YOLO TRAFFIC – Nhóm 2 · Xử lý ảnh.
- Tăng các cỡ chữ 9–11px lên tối thiểu 11–12px; nâng row height bảng 31→35; sửa chữ biểu đồ trang chủ bị tối trên nền navy.
- Trang Thống kê từ 6 KPI đơn giản thành 4 KPI + 6 biểu đồ thực: số lượng đối tượng, tỷ trọng lớp, số phiên theo ngày, confidence trung bình, nguồn dữ liệu, top nguồn xử lý.
- Đưa nút làm mới và xuất báo cáo lên đầu trang Thống kê; các biểu đồ là Tkinter Canvas, **không bổ sung thư viện biểu đồ**.
- Biểu đồ thời gian, nguồn và top lấy tối đa 1.000 bản ghi gần nhất do giới hạn SQL hiện hành, không đại diện tuyệt đối cho toàn bộ lịch sử nếu vượt giới hạn.
- Confidence là điểm tin cậy mô hình, không phải accuracy. Không sinh số liệu giả.
- Không thay YOLO/OCR/tracking và cấu trúc SQL; không huấn luyện AI.

## Thực thi và giới hạn
- `python -m compileall -q .`
- `python -m unittest discover -p 'test_v*_regression.py' -v`
- `python -m unittest test_v21_ui -v`
- Giao diện/SQL/GPU thực tế phải kiểm tra trên Windows vì môi trường kiểm thử này không có đủ dịch vụ và camera.

## Cách chạy
Trên Windows: `SETUP_WINDOWS.bat` khi cài lần đầu, sau đó `RUN_APP.bat`. Hoặc mở PowerShell trong thư mục và chạy `python main.py` sau khi cài requirements. Nếu SQL chưa kết nối, trang thống kê sẽ hiển thị trạng thái không có dữ liệu, không dựng biểu đồ giả.
