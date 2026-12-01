# YOLO Traffic V18 — Tối ưu không cần huấn luyện (2026-11-03)

## Đã sửa trực tiếp từ V17

- GPU NVIDIA: chọn mặc định YOLO11n (<5 GB VRAM), YOLO11s (5–<10 GB), hoặc mô hình CUDA được cấu hình (>=10 GB); người dùng vẫn được chọn model trên GUI. Đây là phân tầng bộ nhớ bảo thủ, **không phải chứng nhận model nào chính xác nhất**.
- Video/camera: giới hạn `imgsz` theo VRAM (<=640, 768, 960, 1280 tương ứng từng bậc) để giảm nguy cơ CUDA out-of-memory trên GTX/RTX nhỏ.
- ANPR: khi detector biển số tải thành công nhưng không phát hiện được biển, mặc định KHÔNG suy đoán biển bằng heuristic hình chữ nhật (có thể nhầm đèn/logo); khi thiếu detector mới giữ fallback cũ. Có thể bật `anpr_heuristic_fallback=yes` trong `[app]` nếu muốn tăng recall và chấp nhận nhiều false positive hơn.
- OCR: không cộng điểm tin cậy giả cho nhiều ảnh tiền xử lý lấy từ cùng một frame. V17 vẫn yêu cầu >=3 lần đọc trùng từ các frame để xác nhận.
- Giữ nguyên GUI và các module SQL Server, lane, reporting, tracking, image/video/camera, cùng toàn bộ bộ công cụ training của V17.

## Kiểm thử đã chạy trong môi trường này

- `python -m unittest test_v17_regression test_v18_regression -v`: **11/11 đạt** (kiểm thử logic với mock; không kiểm thử model thật).
- `python -m compileall -q app`: **đạt**.
- `python quality_check.py`: **49/50 đạt**; kiểm tra sidebar cũ yêu cầu rộng <=112 px không phù hợp với sidebar dễ nhìn của V16.
- Chưa đo accuracy/mAP/FPS hay chạy camera, GPU NVIDIA, OCR thực tế hoặc SQL Server. Không có dataset benchmark, không có model fine-tune, không cam kết accuracy tăng.

## Cách dùng Windows

1. Giải nén toàn bộ ZIP, mở thư mục gốc dự án (không chạy ngay bên trong ZIP).
2. Chạy `SETUP_WINDOWS.bat` nếu chưa có thư viện, hoặc `python -m pip install -r requirements.txt`.
3. Kiểm tra CUDA: `nvidia-smi` và `python -c "import torch; print(torch.cuda.is_available())"`. Nếu in `False`, chọn bản PyTorch CUDA tương thích máy tại pytorch.org.
4. Chạy `RUN_APP.bat` hoặc `python main.py`.
5. Khi nhận diện ảnh/video/camera đầu tiên, Ultralytics hoặc EasyOCR có thể cần tải trọng số. Kiểm tra mạng và log nếu không phát hiện biển số.
6. So sánh cùng video V17/V18 (số xe đúng, số nhầm, biển số đúng nguyên chuỗi, FPS). Tắt `anpr_heuristic_fallback` ưu tiên precision; bật lại khi thiếu biển nhiều và chấp nhận review thủ công.

## Khuyến nghị tiếp theo

Cần khoảng 30–100 ảnh/video ngắn từng bị sai để đo và tinh chỉnh theo lỗi thực tế. Cải thiện mã nguồn không thay thế được dữ liệu kiểm thử.
