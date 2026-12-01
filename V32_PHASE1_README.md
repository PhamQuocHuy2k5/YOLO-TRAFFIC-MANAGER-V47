# YOLO TRAFFIC MANAGER V32 – GIAI ĐOẠN 1 (chỉ cảnh báo nghi vấn)

## Đã thực hiện
- Giữ nguyên phát hiện/đếm phương tiện của V31.
- Thêm `app/violation_engine.py`: ghép người–xe máy bằng vùng hình học, yêu cầu 3 khung hình liên tiếp trước khi phát cảnh báo 3+ người, chỉ một cảnh báo cho một Track ID.
- Lưu ảnh minh chứng thật (`outputs/detected_*_minh_chung/*.jpg`) và `*_nghi_van.csv/json`.
- Bổ sung sheet `Nghi vấn - cần xem` vào Excel thống kê video, bổ sung phần nghi vấn vào giao diện kết quả.
- Thêm bộ tích hợp mô hình mũ: **không** sử dụng COCO để đoán mũ. Chỉ chạy nếu có model YOLO riêng chứa cả nhãn `helmet` và `no_helmet`. Cần thử nghiệm nhãn thực tế, giấy phép và độ chính xác trước khi bật.
- Giữ module nhận diện biển báo V31: chỉ chạy với trọng số chuyên dụng tại `models/traffic_signs.pt`. Không điền nhãn giả.

## Hướng dẫn Windows (PowerShell)
1. Giải nén, mở thư mục chứa `RUN_APP.bat`.
2. Chạy lần đầu ` .\SETUP_WINDOWS.bat `, các lần sau ` .\RUN_APP.bat `.
3. Mở `config.ini` chỉnh **trong mục `[app]`**:
   - `vehicle_only = no` (bắt buộc để phát hiện người).
   - `violation_occupancy_enabled = yes` để thử cảnh báo 3+ người. Mặc định **no** cho đến khi kiểm thử video đại diện.
   - `violation_helmet_enabled = yes` chỉ sau khi đặt model được kiểm chứng ở `models/helmet.pt`; nếu thiếu phần mềm sẽ báo lỗi minh bạch.
   - `traffic_sign_enabled = yes` chỉ sau khi có `models/traffic_signs.pt` phù hợp.
4. Chạy video, xem `outputs/*_nghi_van.csv`, `*_nghi_van.json` và sheet `Nghi vấn - cần xem` trong Excel.

## Chưa hoàn thành / không cam kết
- **Không có** file `helmet.pt` hoặc `traffic_signs.pt` được kèm vào gói. Các tính năng AI này chưa thể chạy ngay.
- Phát hiện chở 3 là dự đoán hình học; dễ sai trong cảnh xe sát nhau, người đi bộ cạnh xe hoặc camera từ trên cao. Không có bộ đo accuracy video thực để nghiệm thu.
- Không phát hiện vượt đèn đỏ, ngược chiều, sai làn trong V32 giai đoạn 1.
- Chưa kiểm thử end-to-end bằng Windows, GPU RTX 3050, SQL Server và video thực của người dùng.
- Biển số/màu biển dùng lại module V31 và cũng chưa được đánh giá chính xác trên video thực.
- Không dùng kết quả AI làm kết luận vi phạm hoặc xử phạt. Các trường hợp 3 người có ngoại lệ pháp luật; người phải xác minh.

## Kiểm thử
Chạy ` .\.venv\Scripts\python.exe -m unittest -v test_v32_violation_engine.py ` để kiểm thử thuật toán mới.

## Lưu ý về các nguồn dữ liệu/mô hình
Không sử dụng mô hình `yolo11s.pt` COCO để nhận diện helmet hoặc đầy đủ biển báo Việt Nam. Cần bộ dữ liệu chuyên biệt và có quyền sử dụng. Có thể tham khảo AI City Challenge 2024 để nghiên cứu nhận diện mũ bảo hiểm.
