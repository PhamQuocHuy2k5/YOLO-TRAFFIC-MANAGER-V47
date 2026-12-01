# V25 — Trạng thái Dừng và biểu đồ báo cáo dễ đọc

## Nút Dừng
- Ở trạng thái CHƯA CHẠY, nút cố định ghi rõ `DỪNG (CHƯA CHẠY)`, màu xám, không thể nhấn.
- Khi ĐANG XỬ LÝ, nút hiển thị đỏ `DỪNG XỬ LÝ` và có thể nhấn.
- Khi người dùng nhấn Dừng, nút chuyển vàng `ĐANG DỪNG...`, khóa để tránh lặp; trạng thái hiển thị việc chờ tác vụ AI hiện tại kết thúc.
- Trạng thái xử lý ảnh đang dừng không bị callback tiến độ OCR cũ ghi đè.
- Nút trở lại CHƯA CHẠY sau khi tác vụ thật sự kết thúc.

**Giới hạn:** GPU YOLO/EasyOCR đã gọi không thể bị ngắt giữa phép suy luận; hệ thống dừng tại điểm kiểm tra tiếp theo. V25 không thay đổi model hoặc đảm bảo độ chính xác khác V24.

## Xuất báo cáo
- Cập nhật tiêu đề PDF đúng Nhóm 2 (bỏ tên V14 cũ).
- PDF bổ sung trang phân tích dữ liệu thực: cơ cấu nguồn ảnh/video/camera và điểm tin cậy trung bình phân theo loại xe. Hai biểu đồ này chỉ xuất hiện nếu có dữ liệu.
- Biểu đồ PDF được nâng cỡ nhãn để rõ hơn; Excel bổ sung định dạng tiêu đề/trục/đường lưới cho biểu đồ phân tích.
- Giữ Excel 8 sheet, 7 biểu đồ V24, xử lý dữ liệu rỗng và lưu vào `outputs` của dự án.

## Kiểm thử
- `python -m compileall -q app`
- 31/31 bài kiểm thử hồi quy V17–V24 đạt (5+6+4+4+4+4+4).
- Đã tạo thử Excel và PDF từ bộ dữ liệu tổng hợp có nhiều loại xe và nguồn đầu vào.
- Chưa chạy GUI Windows/GPU/SQL Server thực tế; cần kiểm tra trên máy người dùng.
