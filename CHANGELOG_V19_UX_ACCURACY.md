# YOLO Traffic Manager V19 — Giao diện & độ tin cậy, không huấn luyện

Bản V19 được chỉnh trực tiếp trên V18, không thay kiến trúc hoặc xóa các mô-đun SQL Server, báo cáo, YOLO, EasyOCR và BoT-SORT.

## Thay đổi đã triển khai

1. Trang **Quản lý dữ liệu** mới dẫn tới lịch sử, kiểm tra kết nối SQL Server, báo cáo, thư mục kết quả. Các nút gọi lại chức năng có sẵn; không mô phỏng dữ liệu.
2. Bảng điều khiển nhận diện trở thành vùng **cuộn được**, không bị cắt nút trên màn hình có chiều cao hạn chế; thu gọn vùng văn bản kết quả.
3. Điều hướng đủ 7 mục; cải thiện màu chữ vùng chọn trong bảng dữ liệu (chữ tối trên nền xanh nhạt).
4. Thao tác bàn phím: Ctrl+O chọn ảnh, Ctrl+Shift+O chọn video, Ctrl+Enter chạy, Escape dừng video/camera, F11 xem tập trung.
5. Ngăn nhận diện chồng chéo; không cho đổi nguồn khi tiến trình đang chạy và không thay loại nguồn nếu người dùng hủy hộp thoại chọn tệp.
6. Cải thiện lọc biển số: **không bác bỏ tất cả biển 9 ký tự chỉ vì được nhận dạng trên ô tô**, vì cấu trúc biển không thể kết luận chắc chắn từ nhãn lớp xe. Duy trì kiểm tra pattern, độ tin cậy OCR và đồng thuận nhiều khung hình của V17–V18.
7. Hiển thị lưu ý rằng `confidence` là độ tin cậy dự đoán, **không phải phần trăm chính xác đo thực tế**.

## Điều chưa được chứng minh

- Chưa có dataset gán nhãn và trọng số mô hình mới; không có kết quả chứng minh tăng accuracy/mAP/Plate Exact Match.
- Chưa chạy ứng dụng với camera thật, model YOLO hoặc SQL Server trên Windows.
- Phải kiểm thử hiển thị trên máy Windows, đặc biệt kích thước màn hình 1366×768.

## Chạy

`python -m pip install -r requirements.txt` rồi `python main.py`.

Kiểm thử logic: `python -m unittest test_v17_regression test_v18_regression test_v19_regression -v`.
