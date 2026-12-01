# YOLO Traffic Manager V20 – Đợt nâng cấp cuối theo SDLC + ADLC

## Đã sửa trực tiếp

- Giữ toàn bộ mã nguồn và chức năng V19: ảnh/video/camera, YOLO, EasyOCR, BoT-SORT, SQL Server, thống kê, xuất báo cáo, 7 trang giao diện.
- Trang **Nhận diện** có thanh điều khiển cố định bên dưới vùng camera: Bắt đầu, Dừng, Kết quả, trạng thái. Nút Dừng chỉ khả dụng khi đang xử lý camera/video, nút Bắt đầu được khóa khi đang chạy.
- Bảng thiết lập bên phải vẫn cuộn được, các thao tác chính không còn bị khuất khi cuộn ở màn hình laptop thấp.
- Đổi nhãn model YOLO11m để không tuyên bố 'chính xác nhất' khi chưa có dữ liệu benchmark.
- Giới hạn số lượt OCR theo track: tối đa `max_reads` khi biển đã ổn định qua nhiều lần đọc và tối đa `3*max_reads` khi hoàn toàn chưa có biển, tránh OCR vô hạn trên xe không thể đọc được biển; vẫn cho phép thử lại nhiều lần.
- Không thay trọng số, không train mới, không xóa cấu hình GPU hoặc SQL Server của máy.

## Chất lượng và giới hạn

- Các test hồi quy V17–V20 và compile Python được ghi trong `V20_TEST_RESULTS.txt`.
- **Chưa đo mức tăng độ chính xác AI** (mAP, Plate Exact Match, FPS) vì chưa có dataset/video gán nhãn hoặc GPU/SQL Server Windows thật.
- Thanh điều khiển mới phải được thử ở Windows 1366×768 và 1920×1080; môi trường này không render được CustomTkinter Desktop.
- Để kiểm chứng tính chính xác: dùng cùng một video, chấm số xe đúng/sai/bỏ sót và biển số đúng toàn chuỗi trước/sau; không dùng confidence làm Accuracy.

## Cách chạy

1. Giải nén ZIP, mở thư mục trong VS Code trên Windows.
2. Chạy `python -m pip install -r requirements.txt`.
3. Chạy `python main.py` (hoặc `RUN_APP.bat`).
4. Kiểm tra GPU `nvidia-smi`; thử ảnh, video, camera, lịch sử, thống kê, SQL Server, báo cáo.
5. Nếu SQL Server chưa kết nối, chỉnh `[sqlserver] server` trong `config.ini` đúng tên instance máy.
