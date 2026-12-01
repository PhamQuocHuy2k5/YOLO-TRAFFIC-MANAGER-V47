# YOLO Traffic Manager – Nhóm 2 | V24 Report Export Fix

## Sửa lỗi không xuất được Excel
- Sửa lỗi `Chart2 must contain at least one data series`: mọi biểu đồ luôn có chuỗi dữ liệu, kể cả khi loại phương tiện, màu biển hay xu hướng chưa có bản ghi.
- Khi không có dữ liệu cho một biểu đồ, ghi rõ `Chưa có dữ liệu` và giá trị 0 (không tạo số liệu giả).
- Giữ nguyên cơ chế lọc từ ngày/đến ngày của báo cáo SQL Server.

## Báo cáo chuyên nghiệp hơn
- Bảng `Dashboard`: KPI, biểu đồ loại phương tiện, cơ cấu màu biển, xu hướng theo thời gian.
- Sheet `Phân tích nâng cao`: thêm 4 biểu đồ về nguồn dữ liệu, nhóm biển, hướng sự kiện và confidence trung bình theo loại.
- Sheet `Hướng dẫn đọc`: giải thích KPI, nguồn dữ liệu và giới hạn của confidence.
- Giữ các sheet chi tiết: Phiên nhận diện, Phương tiện, Biển số, Sự kiện và Xu hướng.
- PDF có biểu đồ tổng hợp và bảng dữ liệu chi tiết về phiên nhận diện, phân loại, biển số, sự kiện (không cắt ở 500 biển số).
- CSV giữ báo cáo thống kê và danh sách biển số.

## Đúng thư mục outputs
- Tự tạo `outputs` trong chính thư mục mã nguồn trước khi lưu.
- Báo cáo có tên `BaoCao_Nhom2_PRO_...` và được lưu vào `<thu_muc_du_an>\\outputs\\`.
- Sau khi xuất thành công, ứng dụng mở đúng thư mục này trong Windows Explorer. Nếu Windows không mở được, hiện đường dẫn.
- Trên Windows, sử dụng nút `Mở thư mục outputs` để đến đúng vị trí, không phụ thuộc thư mục hiện hành của PowerShell.

## Kiểm thử
- `python -m unittest discover -p "test_v*.py"`: 31/31 bài kiểm thử hồi quy đạt (bao gồm 4 bài mới cho xuất báo cáo).
- Kiểm tra xuất Excel với dữ liệu trống và một phần: không còn lỗi thiếu data series.
- Kiểm tra PDF, CSV và đường dẫn outputs bằng dữ liệu tổng hợp kiểm thử, **không phải kết quả đánh giá AI thực tế**.
- Kiểm tra Excel có 7 biểu đồ và 8 sheet.
- Chưa chạy GUI cùng SQL Server trên máy Windows của người dùng; cần thử xuất một khoảng ngày có dữ liệu thật sau khi giải nén.

## Cách sử dụng
1. Giải nén ZIP ra một thư mục mới (không chạy trực tiếp trong ZIP).
2. Nếu đây là máy mới: làm theo `HUONG_DAN_CAI_DAT_SQL_VA_CHAY_YOLO_TRAFFIC_V23_NHOM2.docx` (nếu sử dụng gói kèm hướng dẫn).
3. Chạy `RUN_APP.bat`.
4. Chọn **Báo cáo PRO**; nhập ngày, chọn **EXCEL PRO**, **PDF** hoặc **CSV**.
5. Mở thư mục `outputs` bằng nút trong hộp thoại. Kiểm tra các file được tạo ở đây.

**Ghi chú:** Các biểu đồ dựa trên bản ghi SQL Server. Không thể đánh giá độ chính xác nhận diện (Accuracy, mAP) chỉ từ confidence trung bình.
