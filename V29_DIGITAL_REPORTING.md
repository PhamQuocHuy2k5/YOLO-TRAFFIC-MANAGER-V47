# YOLO Traffic Manager V29 – Báo cáo điều hành số

## Phạm vi đã triển khai
- Giữ các sheet Dashboard, xu hướng, phiên nhận diện, phương tiện, biển số, sự kiện, phân tích nâng cao và hướng dẫn đọc từ V28.1.
- Thêm sheet **Điều hành số**: tự động tạo đoạn nhận xét tiếng Việt từ dữ liệu đã truy vấn, hiển thị lượt người/phương tiện/nhóm khác và các cảnh báo chất lượng dữ liệu.
- Nâng cấp PDF và CSV: có phần diễn giải và đối soát dữ liệu tương tự.
- Thêm nút **JSON DỮ LIỆU SỐ** tại hộp thoại xuất báo cáo. JSON UTF-8 giữ nguyên dữ liệu nguồn và metadata khoảng thời gian, hỗ trợ tích hợp/đối soát nội bộ.
- Tất cả file xuất vào `outputs/` trong dự án, dữ liệu lấy từ `get_report_bundle` hiện có của SQL Server.

## Diễn giải quan trọng
- Các số liệu người và phương tiện trong phần điều hành là **lượt ghi nhận của các bản ghi phân loại**. Chúng **không** tự động là số cá thể duy nhất và có thể khác số sự kiện qua vạch.
- Confidence **không phải** Accuracy / Precision / Recall / mAP.
- Khi dữ liệu trống, báo cáo thể hiện rõ thiếu dữ liệu; không suy diễn kết quả.
- JSON có thể chứa thông tin biển số và đường dẫn nguồn: **chỉ chia sẻ khi được phép**, lưu trữ an toàn và tuân thủ quyền riêng tư.
- Phạm vi nhãn trong phần đếm người/phương tiện hiện gồm các nhãn tiếng Anh/Việt phổ biến; nếu model chuyên dụng có tên lớp khác thì cần bổ sung bảng ánh xạ.

## Kiểm thử
- `python -m unittest discover -p "test_*.py" -q`
- Kiểm thử 51/51 đạt trong môi trường hiện tại (logic/report fixture).
- Chưa chạy Windows CustomTkinter/SQL Server/GPU thực tế; chưa nghiệm thu trực quan Excel trên Microsoft Excel ở máy người dùng.

## Hướng dẫn
- Giải nén, cài đặt theo README và chạy `RUN_APP.bat`.
- Mở **Thống kê > Xuất báo cáo**, chọn khoảng ngày và một trong Excel PRO / PDF / CSV / JSON DỮ LIỆU SỐ.
- Mở thư mục `outputs` để kiểm tra file.
