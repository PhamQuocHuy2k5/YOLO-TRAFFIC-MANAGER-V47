# YOLO Traffic Manager V32.1 — bản sửa sau đánh giá

## Đã sửa trực tiếp trong mã nguồn

1. **Sự kiện nghi vấn được lưu vào SQL Server** cùng phiên phát hiện: thêm bảng `dbo.violation_review_events` (tạo tự động khi phần mềm chạy và SQL Server khả dụng), mỗi bản ghi có loại nghi vấn, Track ID, frame, chứng cứ, trạng thái `can_xac_minh`, số người trên xe (nếu có) và mức confidence (nếu có). Toàn bộ thao tác lưu nằm trong giao dịch SQL hiện có; lỗi thì rollback.
2. **Nghi vấn không đội mũ**: không còn đếm cộng dồn mọi `no_helmet` trong suốt video. Cần quan sát `no_helmet` liên tiếp ở các lần lấy mẫu; khi thấy `helmet`, không rõ hoặc mất xe thì chuỗi quan sát được đặt lại. Cảnh báo chỉ phát một lần theo Track ID, cần xác minh thủ công.
3. **Nghi vấn chở từ ba người**: xác nhận liên tiếp dựa trên nhiều frame, reset khi có khoảng gián đoạn của xe trong video. Kết quả vẫn chỉ là nghi vấn dựa trên vị trí bounding box chồng nhau, không phải bằng chứng vi phạm pháp luật.
4. **Giữ nguyên thống kê video theo loại xe**, OCR, màu biển số, Excel/CSV/JSON, nhận diện vạch đường, mô hình biển báo tùy chọn từ V31/V32.
5. **Bổ sung kiểm thử hồi quy** cho các trường hợp mất quan sát, quan sát trái ngược và hợp đồng lưu SQL.

## Còn thiếu để gọi là hoàn thiện AI

- Chưa có file trọng số thật `models/helmet.pt` và `models/traffic_signs.pt`: không được bật hai tính năng này khi chưa có weights phù hợp, nhãn hợp lệ, nguồn/giấy phép rõ ràng, và kiểm chứng hiệu quả trên dữ liệu Việt Nam.
- Nhận diện chở ba người chỉ dùng ghép ROI; dễ nhầm người đi bộ đứng gần xe. Chưa đo độ chính xác thực tế.
- Vượt đèn đỏ, ngược chiều, sai làn chưa triển khai. Các chức năng này cần hiệu chỉnh theo vị trí camera, vạch dừng, hướng đường và trạng thái đèn.
- Chưa benchmark GPU RTX 3050 / PyTorch CUDA / SQL Server trên máy Windows của người dùng.
- Không có dữ liệu video được gán nhãn để tính Precision, Recall, mAP, sai số đếm, FPS thực tế.

## Chạy trên Windows

1. Giải nén tệp ZIP, vào thư mục có `RUN_APP.bat`.
2. Máy mới: chạy `SETUP_WINDOWS.bat` một lần, thiết lập SQL trong `config.ini` và SQL Server theo `sql/` nếu cần.
3. Các lần chạy sau: `RUN_APP.bat`.
4. Muốn thử cảnh báo chở từ ba người, sửa `config.ini`:
   ```ini
   vehicle_only = no
   violation_occupancy_enabled = yes
   violation_helmet_enabled = no
   traffic_sign_enabled = no
   ```
   Chạy video có nhiều xe máy và kiểm tra kết quả Excel tại `outputs/`, bảng `dbo.violation_review_events`, cùng ảnh chứng cứ nếu phần mềm có lưu.
5. Kiểm tra hồi quy: `.venv\\Scripts\\python.exe -m unittest discover -p "test_*.py"`.

**Lưu ý:** Bảng SQL chỉ tạo khi ứng dụng truy cập được SQL Server bằng tài khoản có quyền CREATE TABLE. Việc đã chạy test trên Linux không xác nhận Windows/SQL/GPU sẽ chạy đúng. Chưa được kết luận vi phạm pháp luật từ video; mọi kết quả đều cần người xác minh.

## Đối chiếu số lượng xe bằng dữ liệu thực tế

- Đếm thủ công số cá thể thực tế trong video, điền file `mau_doi_chieu_so_xe.csv` (đổi tên ví dụ thành `videoA_truth.csv`). Đây là số đã được người xem kiểm tra chứ không phải số giả lập.
- Xác định tệp `outputs/<ten_video>_thong_ke.json` được phần mềm xuất.
- Chạy: `.venv\\Scripts\\python.exe tools\\evaluate_video_counts.py outputs\\<ten_video>_thong_ke.json videoA_truth.csv`.
- Đọc kết quả `total_absolute_error` và `class_count_mae` theo từng loại. Đây chỉ là **sai số đếm**, không thay thế đánh giá precision/recall/mAP trên dữ liệu có gán nhãn từng bounding box.
