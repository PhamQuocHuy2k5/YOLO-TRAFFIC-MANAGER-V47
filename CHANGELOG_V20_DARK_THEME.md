# YOLO Traffic Manager V20 — Giao diện tối (phục hồi nền cũ)

- Giữ nguyên mã nguồn YOLO, EasyOCR, BoT-SORT, xử lý video/camera, SQL Server, báo cáo và công cụ huấn luyện.
- Đổi giao diện CustomTkinter trở lại chế độ `dark` giống phong cách trước V15.
- Cập nhật nền chính, thanh bên, thẻ, tiêu đề bảng, ô văn bản, vùng hiển thị kết quả và màu chữ để dễ đọc trên nền tối.
- Đồng bộ màu của nút menu đang chọn, nút phụ, thanh điều khiển, danh sách Treeview và vùng chọn dòng.
- Tiếp tục dùng xanh dương làm màu thao tác chính và xanh/đỏ/vàng cho trạng thái.

## Kiểm tra
- `python -m compileall -q app main.py`: đạt.
- `python -m unittest -q test_v17_regression test_v18_regression test_v19_regression test_v20_regression`: 19/19 đạt.
- Chưa chạy GUI thực tế trên Windows, GPU NVIDIA, camera hoặc SQL Server trong môi trường đóng gói.

## Chạy
Giải nén ZIP, cài thư viện trong requirements.txt và chạy `python main.py` hoặc `RUN_APP.bat`.

Lưu ý: Đây là chỉnh sửa **màu giao diện**, không phải phiên bản cải thiện model AI hay tăng độ chính xác nhận diện.
