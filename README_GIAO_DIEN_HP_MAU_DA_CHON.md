# YOLO Traffic Manager — Giao diện HP theo ảnh mẫu

## Đã thay đổi
- Trang chủ tổ chức lại theo ảnh đã chốt: thanh thao tác nằm ngang phía trên, khung video/ảnh lớn bên trái, thống kê phương tiện và danh sách biển số đã lưu bên phải, nhật ký tác vụ + nút xuất báo cáo phía dưới.
- Menu bên trái gọn và rõ; logo HP là hình monogram riêng, không còn ô chữ HP đơn điệu.
- Bỏ khối giới thiệu lớn ở đầu trang chủ, không còn tên phiên bản/GPU trên tiêu đề.
- Không tạo dữ liệu mẫu để làm đẹp giao diện. Số thống kê chỉ có khi xử lý hoặc có dữ liệu SQL thực tế.
- Chức năng nhận diện ảnh/video/camera, theo dõi, OCR, SQL Server và xuất dữ liệu tiếp tục sử dụng cùng các hàm xử lý như bản trước.
- Các tùy chọn mô hình và biểu đồ vẫn còn dưới phần nội dung chính, có thể cuộn xuống.

## Kiểm thử
- `python -m unittest discover -p "test_*.py" -q`: 92/92 đạt trong môi trường kiểm thử code.
- `python -m compileall -q app`: không lỗi cú pháp.
- Chưa chạy GUI thực trên Windows cũng như đo độ chính xác AI/GPU/SQL Server trên máy người dùng. Ảnh tham chiếu là bản thiết kế, không phải ảnh chụp phần mềm.

## Cài đặt, chạy
1. Giải nén vào thư mục **mới**, không đè trực tiếp bản dự phòng.
2. Mở PowerShell trong thư mục chứa RUN_APP.bat.
3. Lần đầu: `./SETUP_WINDOWS.bat` (trên PowerShell nên chạy `.\\SETUP_WINDOWS.bat`).
4. Lần sau: `.\\RUN_APP.bat`.
5. Nếu xuất hiện lỗi, sao chép toàn bộ thông báo từ PowerShell.

## Lưu ý
- Thiếu model riêng cho biển báo và mũ bảo hiểm; các tính năng đó không phải chức năng demo đã nghiệm thu.
- Biển số và màu biển phụ thuộc chất lượng video/model; không coi ảnh mockup là số liệu thật.
