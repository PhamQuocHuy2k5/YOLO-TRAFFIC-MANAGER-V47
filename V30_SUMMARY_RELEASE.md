# YOLO Traffic Manager V30 – Tóm tắt nhận diện

## Đã triển khai
- `app/recognition_summary.py`: chuẩn hóa các nhãn Việt/Anh; tách người, phương tiện, khác; sinh câu diễn giải tiếng Việt từ số liệu thật.
- `app/gui.py`: kết quả ảnh/video/camera hiển thị câu tóm tắt tự động trước bảng chi tiết; video/camera có nêu rõ phương pháp đếm (qua vạch, track ổn định hoặc fallback đồng thời). Khi phát video có đếm qua vạch, tóm tắt cập nhật trong khung realtime.
- `app/reporting.py`: Excel có sheet `Tóm tắt nhận diện` chứa đoạn văn, cơ cấu người/phương tiện và biểu đồ cột/thanh theo loại xe; PDF, JSON, CSV và sheet Điều hành số nhận thêm câu diễn giải bằng tiếng Việt, từ SQL Server.
- `test_v30_recognition_summary.py`: kiểm tra phân loại, tổng số, ngữ nghĩa đếm và kết quả rỗng.

## Giới hạn
- Bảng chi tiết SQL được cộng theo lượt ghi nhận; không đủ thông tin để suy diễn track duy nhất hoặc lượt qua vạch cho từng phiên từ các bản ghi tổng hợp. Phần báo cáo kỳ nêu rõ hạn chế này.
- Mọi số liệu trong thử nghiệm là fixture, không phải mAP/Accuracy AI.
- Kiểm thử tự động/biên dịch mã nguồn và thử xuất tệp thành công trên Linux. Chưa xác thực GUI Windows, CUDA, OCR, kết nối SQL Server hoặc camera thật trong môi trường này.
- Phần mềm giữ lại tất cả tính năng V29, bao gồm tùy chọn model biển báo; cần trọng số chuyên dụng phù hợp và xác minh thực tế.
