# V22 – Sửa nút Dừng xử lý

## Nguyên nhân
Ở V21, nút Dừng cố định chỉ được bật khi nguồn là video/camera. Khi nhận diện ảnh (đặc biệt giai đoạn OCR biển số 1/3...), nút Dừng bị vô hiệu hóa và nút nhận diện thông thường ghi 'ĐANG XỬ LÝ...' nên không thể yêu cầu hủy.

## Đã sửa
- Nút Dừng cố định hoạt động cho cả ảnh, video và camera.
- Nút trong trang Nhận diện và Trang chủ đổi thành 'DỪNG NHẬN DIỆN' trong lúc xử lý ảnh.
- ESC yêu cầu dừng cả ảnh đang chạy.
- Ảnh: sử dụng `threading.Event` và callback để dừng theo cơ chế cooperative cancellation tại nhiều điểm trong pipeline, gồm trước/sau YOLO, trước/từng lượt OCR, trước khi ghi file.
- Khi hủy xử lý ảnh, không ghi kết quả chưa hoàn tất vào SQL Server; giao diện hiển thị 'Đã dừng theo yêu cầu' thay vì thông báo lỗi.
- Khi người dùng dừng video/camera, trạng thái kết thúc hiển thị 'Đã dừng theo yêu cầu'. Luồng video/camera tiếp tục hoàn thành dọn dẹp và lưu kết quả đã xử lý theo cơ chế trước đó.

## Giới hạn cần biết
Một lời gọi YOLO/EasyOCR đang chạy trên GPU không thể bị ngắt ngay ở giữa lệnh. Nút Dừng yêu cầu dừng và việc dừng xảy ra khi thao tác AI hiện tại trả quyền điều khiển về Python. Độ trễ tùy thuộc thời gian suy luận.

## Kiểm tra tự động
- `test_v22_stop.py`: 4/4 kiểm tra mã nguồn cơ chế dừng.
- Các bộ hồi quy V17–V21: 23/23 kiểm tra đạt.
- Cú pháp Python: đạt.
- Chưa chạy giao diện trên Windows/GPU, cần thử thực tế trước khi chốt bản nộp.
