# YOLO Traffic Manager V33.1 — giao diện tối giản

## Thay đổi giao diện
- Chủ đề Dark Slate / muted blue theo phong cách desktop chuyên nghiệp, không dùng dải màu neon nhiều sắc.
- Trang tổng quan gọn hơn, ưu tiên vùng hình ảnh/video và kết quả thay vì lời quảng bá.
- Sidebar rút gọn, loại bỏ xe hoạt hình trang trí; giữ trạng thái SQL Server thực.
- Nút và các nhóm tuỳ chọn dùng câu chữ nhất quán, ít viết hoa hơn.
- Giữ tất cả hàm callback, tên biến, đường dẫn SQL, tracking, OCR và xuất báo cáo từ V33.

## Cài đặt
Giải nén và mở PowerShell trong thư mục chứa RUN_APP.bat. Chạy SETUP_WINDOWS.bat lần đầu, sau đó RUN_APP.bat.

## Trạng thái xác minh
Kiểm tra cú pháp và bộ unittest được chạy trong môi trường đóng gói. Chưa có thử nghiệm giao diện trực quan và video đầu-cuối trên Windows/RTX 3050. Nếu cần giữ môi trường cài đặt cũ, thay riêng file `app/gui.py` sau khi sao lưu là được.
