# YOLO Traffic Manager — giao diện HP

- Bản này triển khai lại thanh tiêu đề, bảng màu xanh đen, điều hướng xanh và thương hiệu **HP** theo phương án giao diện đã chọn. Tên hiển thị không có số phiên bản, khẩu hiệu hoặc trạng thái GPU.
- Giữ nguyên các trang hiện có và mã nhận diện, thống kê, theo dõi, OCR, SQL, xuất Excel/PDF/CSV/JSON. Không thay thuật toán nhận diện khi chưa có phép đo chứng minh tăng độ chính xác.
- **Biển báo: KHÔNG ĐƯỢC NGHIỆM THU.** Bộ ZIP không có `models/traffic_signs.pt`; công tắc đã được ẩn và runtime biển báo bị vô hiệu hóa. Mã tùy chọn được giữ để nghiên cứu sau này, nhưng không đưa vào chức năng demo.
- Phần mềm cần cài đặt thư viện bằng `SETUP_WINDOWS.bat` trên Windows, sau đó chạy bằng `RUN_APP.bat`. Cần thử nghiệm thực tế với GPU, video và SQL trên máy đích.
- Ảnh mẫu là thiết kế tham khảo; bố cục CustomTkinter được điều chỉnh theo hình, không phải bản sao pixel-perfect.
