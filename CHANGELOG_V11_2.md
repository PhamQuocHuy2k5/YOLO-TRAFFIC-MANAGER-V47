# V11.2 Accuracy Pro

- Tăng confidence mặc định 0.38, ngưỡng class chặt hơn.
- Chế độ vehicle-only mặc định: không vẽ person gây rối khi mục tiêu là thống kê phương tiện.
- Sửa lỗi preview vẽ raw YOLO box confidence thấp: giờ chỉ vẽ box đã qua bộ lọc cuối.
- YOLO11m mặc định cho ảnh/độ chính xác; video vẫn giữ tuning CPU/CUDA realtime.
- ANPR ảnh tĩnh dùng high-accuracy preprocessing, super-resolution và nhiều biến thể OCR.
- Bật kiểm tra pattern biển số Việt Nam + consensus chặt hơn.
- Khu vực kết quả lớn hơn, bảng điều khiển hẹp hơn.
- Thêm nút Mở rộng/Thu gọn và double-click vào preview để xem lớn.
- Ảnh/video tự fit theo kích thước panel thật thay vì cố định 860x590.
