# YOLO Traffic Manager – HP UI | Gói hoàn thiện để thử nghiệm & bảo vệ

Ngày rà soát: 14/11/2026. Đây là **bản đã kiểm thử mã nguồn**, KHÔNG phải bằng chứng độ chính xác AI trên bộ video thật.

## Điều chỉnh thực tế
- Giữ giao diện HP xanh đen; không STS, không khẩu hiệu, không phiên bản/GPU trên tiêu đề.
- Sửa phân loại phương pháp thống kê video: track ổn định khác số đối tượng đồng thời ước lượng.
- Báo cáo JSON thêm `total_other_classes`; tách `total_vehicles` và `total_people`.
- Chỉ tính `readable_plates_count` với biển có chuỗi hợp lệ/không phải “Không đọc được”.
- Khóa `traffic_sign_enabled` ở False vì gói không có model `models/traffic_signs.pt` đã kiểm chứng.
- Thêm `KIEM_TRA_DEMO.bat`, `test_v35_demo_quality.py` để phát hiện lỗi tổng hợp báo cáo.
- Không tự sửa threshold YOLO tùy tiện vì thiếu bộ video gán nhãn để đánh giá tác động.

## Hướng dẫn PowerShell
Mở PowerShell ở thư mục có `RUN_APP.bat`, `SETUP_WINDOWS.bat`.
- Lần đầu: `./SETUP_WINDOWS.bat` (trên PowerShell Windows dùng `.\SETUP_WINDOWS.bat`).
- Các lần sau: `.\RUN_APP.bat`.
- Trước demo: `.\KIEM_TRA_DEMO.bat`.
- Kiểm tra GPU: `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
- Đối chiếu số xe: `.\.venv\Scripts\python.exe tools\evaluate_video_counts.py outputs\video_thong_ke.json mau_doi_chieu_so_xe.csv` (đổi đúng tên output và điền số thực tế vào CSV).

## Chưa được nghiệm thu
1. CUDA trên laptop RTX 3050: cần kiểm tra torch đúng môi trường .venv.
2. Độ chính xác YOLO/tracking/OCR/màu biển trên video địa phương: cần gán nhãn, đối chiếu.
3. Kết nối SQL Server thực tế, truy vấn sau lưu và đối chiếu với báo cáo.
4. Mũ bảo hiểm, biển báo: thiếu model chuyên dụng; không demo thành chức năng đã hoạt động.
5. Chở 3 người: heuristic, có thể nhầm người đứng sát xe; chỉ cảnh báo cần xác minh.

## Demo gợi ý
1. Chạy app; 2. Chọn ảnh; 3. Thử vạch đường; 4. Chọn video 15–40 giây; 5. Xem số track/xe/người; 6. Xuất JSON/CSV/Excel; 7. Kiểm tra biển số nếu có ảnh rõ; 8. SQL Server nếu kết nối đã thử.

## Bằng chứng kiểm thử
`python -m unittest discover -p "test_*.py" -q`: 92/92 đạt ở môi trường xây dựng (không có các thư viện AI/GPU/SQL để chạy end-to-end). `python -m compileall -q app tools` đạt. Các tệp ZIP được kiểm tra CRC trước bàn giao.
