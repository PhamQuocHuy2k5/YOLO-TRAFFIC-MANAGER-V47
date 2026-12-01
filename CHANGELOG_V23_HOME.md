# V23 – Trang chủ: nhận diện gần đây và hình xe

- Giữ V22 với nút Dừng, theme tối, thống kê nâng cao và logo.
- Thêm minh họa xe bằng vector (Tkinter Canvas) ở chân sidebar, không phụ thuộc ảnh bên ngoài.
- Thay bảng phiên xử lý gần đây trên trang chủ bằng thẻ biển số OCR gần đây lấy từ dbo.license_plate_events trên SQL Server.
- Hiển thị thời gian, biển số, loại xe, độ tin cậy OCR và ảnh kết quả nếu file output vẫn tồn tại. Ảnh là kết quả toàn khung, không được hiểu là ảnh crop riêng chiếc xe.
- Nếu chưa có biển số, hiện thông báo trung thực. Không dùng biển số hay % giả.
- Nút Chi tiết mở trang Lịch sử. Không thay đổi logic nhận diện, SQL schema, hay thuật toán OCR.

Kiểm thử logic/định dạng có thể chạy ở môi trường không có CUDA; cần kiểm thử thủ công trên Windows để kiểm tra hiển thị các dòng lịch sử và ảnh thật.
