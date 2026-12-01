# V12.1 Fast Precision Pro

Bản này tập trung xử lý đúng lỗi thực tế trên máy CPU: bấm nhận diện ảnh nhưng phải chờ quá lâu.

## Tối ưu tốc độ ảnh tĩnh
- CPU mặc định dùng **YOLO11s**; máy CUDA mặc định dùng **YOLO11m**.
- Ảnh trên CPU dùng `imgsz=960`, tắt TTA mặc định.
- Chỉ bật tile khi ảnh thật sự lớn (`>= 2200px` trên CPU), tránh một ảnh bị YOLO chạy lặp nhiều lần.
- ANPR ảnh CPU chỉ ưu tiên tối đa 5 xe lớn/rõ nhất thay vì quét tới 20 xe.
- CPU dùng pipeline OCR nhanh; CUDA vẫn giữ pipeline OCR chất lượng cao.
- Kết quả nhận diện xe được hiển thị **ngay trước khi ANPR hoàn tất**, nên giao diện không còn cảm giác đứng hình.
- Progress bar và trạng thái hiển thị từng giai đoạn: nạp model → nhận diện xe → lọc box → OCR biển số → lưu kết quả.

## Tối ưu độ chính xác
- Confidence mặc định 0.38; slider không cho hạ dưới 0.35 để giảm box giả.
- Giữ toàn bộ bộ lọc box trùng/sai lớp từ V12.
- Giữ regex/voting biển số Việt Nam và bộ lọc chất lượng crop.

## Video / Camera
- Vẫn phát video đồng thời với YOLO realtime.
- CPU mặc định dùng YOLO11s ở 640px; CUDA có thể dùng YOLO11m ở độ phân giải cao hơn.
- OCR vẫn chạy thread nền để hạn chế giật video.

## Kiểm thử offline
- `quality_check.py`: **32 PASS / 0 FAIL**.
- Có thêm test riêng xác nhận ảnh CPU nhỏ chỉ gọi YOLO 1 lần, dùng 960px, không bật TTA, preview xuất hiện trước ANPR và progress đạt 100%.
