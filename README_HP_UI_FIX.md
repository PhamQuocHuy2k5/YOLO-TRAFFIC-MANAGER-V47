# YOLO Traffic Manager — HP UI Fix (V40 nội bộ)

## Nâng cấp từ V38/V39
- Trang chủ chuyển sang khung cố định, không cuộn toàn trang. Thanh thao tác và báo cáo luôn nằm trong bố cục chính; chỉ bảng biển số có thanh cuộn riêng. Các biểu đồ toàn bộ lịch sử vẫn nằm trong trang Báo cáo & thống kê.
- Khung preview co giãn theo kích thước thực tế và tỉ lệ DPI, giữ nguyên tỉ lệ ảnh, không ép khung tối thiểu 820×500.
- Bảng biển số phiên hiện tại lấy từ bộ nhận diện, hiển thị loại xe, màu, Track ID, điểm OCR (không phải độ chính xác). Dữ liệu SQL cũ vẫn xem ở Lịch sử & biển số. Không lấy dữ liệu phiên cũ làm kết quả phiên mới.
- Tách số người, phương tiện và lượt qua vạch. Giữ rõ chế độ đếm qua vạch của camera; không gọi số track/ước lượng là số xe chính xác tuyệt đối.
- Sửa callback hoàn tất video dùng biến thời gian chưa khai báo. Đọc dữ liệu thời gian/FPS từ last_analytics.
- Nút dừng/tạm dừng và lựa chọn model có trạng thái phù hợp khi xử lý. Log cập nhật theo thao tác và kết quả thật.
- Không thay model, detector, OCR, SQL, config.ini, dữ liệu outputs hoặc benchmark. Biển báo vẫn tắt và mũ bảo hiểm vẫn cần model riêng.

## Cài bản vá nhỏ
1. Đóng phần mềm. Mở PowerShell ở thư mục chứa main.py, RUN_APP.bat, app/gui.py (V38 hoặc V39).
2. Sao lưu app/gui.py trước khi giải nén HP_UI_Fix.zip vào thư mục dự án, chọn ghi đè app/gui.py. Phải có app/dashboard_state.py mới.
3. Chạy .\RUN_APP.bat. Không cần cài lại nếu .venv hiện có chạy được.
4. Nếu cần rollback, phục hồi gui.py từ bản sao lưu. Có thể giữ dashboard_state.py vì phiên bản cũ không import tệp này.

## Nghiệm thu
- compileall app benchmark: PASS.
- unittest discover -p test_*.py trên V39 đã vá: 120/120 PASS (112 cũ + 8 mới, gồm kiểm tra helper và mô phỏng callback bằng mock).
- Chưa chạy giao diện thật: môi trường Linux thiếu CustomTkinter, Ultralytics, EasyOCR, pyodbc; không xác minh Windows hay GPU/SQL. Không đánh giá tăng tỷ lệ AI trong bản vá này.
- Kiểm tra trên Windows: (a) mở app và đảm bảo toolbar/top, video, bảng đếm, biển số và nút xuất đều thấy khi maximize; (b) chọn ảnh, thay đổi kích thước cửa sổ, chuyển trang; (c) video ngắn, thử dừng/tạm dừng và chạy hết; (d) kiểm tra thống kê và bảng biển số chỉ thuộc phiên hiện tại; (e) mở lịch sử và xuất báo cáo; (f) chạy RUN_BENCHMARK.bat riêng nếu đã có dataset. Nếu vẫn tràn ở DPI cao, cung cấp screenshot và Display Scale của Windows.
