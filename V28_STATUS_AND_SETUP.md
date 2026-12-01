# YOLO Traffic V28 – Kết quả triển khai thực tế (giai đoạn 1)

## Phần đã thay đổi trong mã nguồn

- Tích hợp `app/traffic_signs.py` vào `app/detector.py` (ảnh/video/camera).
- Thêm công tắc **Nhận diện biển báo (model chuyên dụng)** vào bảng bên phải của trang Nhận diện.
- `config.ini` mặc định `traffic_sign_enabled = no`. Khi không bật, mô hình biển báo không được tải và không chạy.
- Cần một **weights YOLO chuyên dụng có thật**, được đặt tại `models/traffic_signs.pt`, hoặc đổi `traffic_sign_model`. Không có weights trong ZIP.
- Nhãn được ánh xạ sang tiếng Việt với một số lớp đã biết; lớp mới hiển thị nhãn gốc, không giả mạo khả năng nhận diện biển báo Việt Nam.
- Pipeline dùng cùng model được cache, suy luận biển báo mỗi `traffic_sign_stride` frame (mặc định 5), giữ overlay giữa các frame để giảm tải. Nhận diện trực tiếp từ frame gốc; không lấy ảnh có box YOLO làm đầu vào biển báo.
- Kết quả biển báo hiện được vẽ lên ảnh/video xuất và metadata live. Chưa được lưu thành bảng SQL riêng; chưa có thống kê biển báo trong báo cáo.
- Thêm `tools/evaluate_detections.py`: đánh giá Precision/Recall/F1 theo lớp với dữ liệu được gán nhãn; không gọi sai chỉ số này là mAP.

## Những phần chưa hoàn thành trong Master Directive V28

- Chưa có kết quả so sánh mAP/FPS trước-sau, chưa chứng minh tăng độ chính xác xe/người/làn đường.
- Chưa có model traffic-sign chuyên dụng phù hợp Việt Nam, chưa có benchmark biển báo và dịch đầy đủ nhãn.
- Chưa kiểm thử trực tiếp GUI Windows, CUDA NVIDIA, SQL Server, camera hoặc video thực.
- Chưa cập nhật sơ đồ và báo cáo học phần theo phiên bản cuối.
- Tính năng nút Dừng và scroll vẫn dựa trên code V27 trước đó; chưa xác nhận nghiệm thu mới.

## Cách chạy Windows

1. Sao lưu nguyên dự án và cơ sở dữ liệu trước khi nâng cấp.
2. Giải nén V28 tại một thư mục mới.
3. Chạy `SETUP_WINDOWS.bat` nếu chưa cài thư viện, chỉnh `config.ini` đúng SQL instance.
4. Nếu có model biển báo **đáng tin cậy với nhãn đúng**, đặt vào `models/traffic_signs.pt`.
5. Chạy `RUN_APP.bat`. Trong trang **Nhận diện**, bật công tắc biển báo nếu weights đã sẵn sàng.
6. Thử ảnh rồi video ngắn, đánh giá kết quả trên tập ảnh đã gán nhãn; khi dùng `confidence=0.4` không được coi confidence là Accuracy.

Nếu thiếu weights, để công tắc tắt. Khi bật mà thiếu weights, GUI phải báo lỗi thay vì giả vờ chạy.

## Ví dụ benchmark có nhãn

Chuẩn bị 2 JSON: ground truth và predictions. Mỗi entry là `{"image_id":"a.jpg","class":"car","box":[10,20,100,130]}`; predictions thêm `"confidence":0.85`. Đặt cả hai cùng hệ tọa độ điểm ảnh.

`python tools/evaluate_detections.py --truth labels.json --predictions predicted.json --output outputs/benchmark_v28.json`

Thực hiện với cùng tập dữ liệu và ngưỡng cho baseline và V28. Với mAP thực sự, dùng Ultralytics `model.val` trên tập dataset chuẩn đã gán nhãn.
