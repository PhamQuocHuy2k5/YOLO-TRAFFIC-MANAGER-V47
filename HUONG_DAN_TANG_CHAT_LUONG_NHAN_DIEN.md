# Hồ sơ ưu tiên chất lượng nhận diện – bản HP

Các thay đổi so với bản HP trước:

- **Mũ bảo hiểm:** truyền `imgsz=832` vào YOLO chuyên dụng thay vì mặc định 640; nhận diện mỗi **5 khung** thay vì 10 khung để tăng cơ hội quan sát. Vẫn yêu cầu nhiều quan sát nhất quán trước khi gắn cờ nghi vấn. Việc tăng kích thước có thể khiến CPU chậm hơn và chưa được chứng minh tăng F1 trên video người dùng.
- **Video khi chạy CPU:** `cpu_video_size=768` thay vì 640 để giữ nhiều chi tiết hơn ở xe nhỏ; đổi lại FPS có thể giảm. CUDA giữ profile trước (960) phù hợp kiểm thử RTX 3050 4GB.
- **Giữ nguyên** ngưỡng confidence 0.45 của mũ và các ngưỡng phân loại phương tiện vì thay tùy tiện có thể tăng false positives.
- **Không tự bật** nhận diện mũ nếu thiếu model: cần tải đúng file `models/helmet.pt`, kiểm tra class metadata, bật chức năng sau khi thử được.
- **Biển báo** vẫn tắt vì thiếu model có kiểm chứng.

## Kiểm chứng tăng chất lượng (bắt buộc trước khi công bố chính xác)

1. Chạy cùng 3 video trên bản cũ và bản mới; chú ý thiết lập giống nhau và thống kê theo cùng định nghĩa.
2. Gán nhãn thủ công đối tượng (ô tô, xe máy, xe tải, người) và mũ bảo hiểm (có/không/không rõ).
3. Đo Precision, Recall, F1 từng lớp và MAE số xe; ghi kèm FPS, thời gian xử lý, tỷ lệ OCR đúng *nguyên biển*.
4. Nếu quá chậm, chỉnh `cpu_video_size=640` hoặc `violation_helmet_imgsz=640` và `violation_helmet_stride=10` để hoàn nguyên.
5. Model mũ cộng đồng có thể nhận nhầm mũ thời trang, nón lá, mũ bảo hộ; kết quả chỉ là nghi vấn, cần xem lại bằng chứng.

## Chạy

- Cài môi trường mới: `SETUP_WINDOWS.bat`
- Cài model nếu cần: `CAI_MODEL_MU_BAO_HIEM.bat`
- Chạy: `RUN_APP.bat`
- Test mã nguồn: `.venv\Scripts\python.exe -m unittest discover -p "test_*.py"`
