# V12 Precision Realtime Pro

## Sửa lỗi quan trọng
- Sửa lỗi runtime ở `detect_video()` của V11.2: biến cấu hình runtime chưa được khởi tạo.
- Đồng bộ ngưỡng Confidence trên giao diện với ngưỡng lọc cuối; không còn giữ box yếu chỉ vì ngưỡng nội bộ thấp hơn.
- OCR async chỉ đánh dấu một lần thử khi job thực sự được đưa vào hàng đợi.
- Cache khung biển số có TTL để tránh vẽ khung cũ khi xe đã di chuyển.

## Chính xác hơn
- Lọc box nhiều tầng: class threshold + minimum area + IoU + Intersection-over-Min-Area.
- Giảm box lồng nhau và xung đột car/bus/truck.
- Class hiển thị theo voting ổn định của Track ID thay vì tin một frame.
- Confidence mặc định 0.40; giao diện giới hạn tối thiểu 0.30.
- ANPR dùng consensus nhiều frame, kiểm tra mẫu biển Việt Nam và sửa một số nhầm lẫn OCR theo vị trí ký tự.
- Phân tích màu biển trên vùng trung tâm để giảm ảnh hưởng khung/viền.

## Realtime & giao diện
- Video vẫn phát đồng thời với nhận diện; OCR/SQL không chặn preview.
- Nút `Xem lớn` mở cửa sổ preview riêng, cập nhật realtime.
- `Mở rộng` ẩn panel phải để tăng không gian xem.
- Fit ảnh/video theo kích thước panel thực tế, không ép kích thước vượt vùng hiển thị.
- Mặc định maximize cửa sổ khi hệ điều hành hỗ trợ.

## Báo cáo
- Excel/PDF/CSV đổi nhãn V12; Excel PRO giữ KPI + cột + doughnut + xu hướng tăng/giảm.

## Kiểm thử
- Thêm `quality_check.py`: kiểm thử cấu hình, lọc box, OCR/regex/consensus, pipeline video giả lập thực bằng OpenCV, và xuất Excel/PDF/CSV.
- Thêm `TEST_QUALITY.bat` để chạy kiểm thử nhanh trên Windows.
