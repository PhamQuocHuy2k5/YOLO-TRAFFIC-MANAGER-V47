# YOLO Traffic Manager HP — bản vá V40 Tech

Đóng phần mềm. Tại thư mục V39 có main.py, RUN_APP.bat và benchmark/run.py, sao lưu app/gui.py và assets/hp_monogram.png. Giải nén bản vá ghi đè đúng thư mục. Không ghi đè config.ini, .venv, models, SQL hoặc outputs. Mở lại bằng RUN_APP.bat.

Trang chủ cố định, preview co giãn, bảng biển số theo phiên hiện tại, tách người/xe/lượt qua vạch. Logo HP hình học nghiêng, gradient bạc xanh, nét mạch tối giản, không khẩu hiệu. Bản vá không thay thuật toán AI.

Mở Báo cáo và thống kê > Đánh giá AI. Chọn file nhãn COCO JSON và thư mục ảnh thật tương ứng, nhập tên dataset, lớp có nhãn, model, kích thước, thiết bị. Kiểm tra dataset trước. So sánh trên val, chỉ một cấu hình đã khóa trên test. Nhấn Bắt đầu đánh giá; xem log, chỉ mở kết quả khi tiến trình thành công và đủ file. Excel chứa biểu đồ. Không có dataset thì không có chỉ số. Không chạy nhận diện và benchmark đồng thời trong cùng ứng dụng. Model có thể cần tải lần đầu. Benchmark chỉ đánh giá detector, chưa đối chiếu COCOeval hoặc đánh giá toàn pipeline.

Kiểm thử: compileall và 124/124 unittest PASS trong môi trường kiểm tra. Chưa chạy giao diện Windows, CUDA, SQL hoặc benchmark AI thực tế. Chưa chứng minh cải thiện độ chính xác. Dataset và trọng số không đóng gói. Cần kiểm tra bố cục thực tế theo DPI Windows.
