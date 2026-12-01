YOLO Traffic Manager V14.0 - Models

1) Vehicle detector:
   Ultralytics tự tải yolo11m.pt / yolo11s.pt / yolo11n.pt khi cần.
   - V14.0: CPU mặc định ưu tiên yolo11s.pt để giảm latency; CUDA ưu tiên yolo11m.pt.
   - Có thể chuyển yolo11s.pt nếu máy CPU yếu và cần tốc độ hơn.

2) Vietnamese license plate detector (ưu tiên cao nhất):
   models/vn_license_plate.pt
   - Nếu có model fine-tune biển số Việt Nam, đặt file này tại đây.
   - V14.0 tự ưu tiên model local này theo cấu hình hiện tại.

3) Fallback license plate detector:
   models/license_plate_detector.pt
   - Nếu chưa có vn_license_plate.pt, app tự tải model YOLO11 phát hiện biển số theo config.ini.

4) OCR:
   models/easyocr/
   - EasyOCR tải model trong lần chạy đầu.

5) Super-resolution:
   models/FSRCNN_x3.pb
   - Chỉ dùng khi phù hợp; CPU có thể tự bỏ qua để giữ video realtime.
