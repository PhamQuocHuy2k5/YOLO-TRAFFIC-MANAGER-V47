# YOLO TRAFFIC MANAGER V33 — GÓI MÃ NGUỒN + DEMO MÔN XỬ LÝ ẢNH

## Phiên bản và độ tin cậy
- Phát triển từ mã nguồn V32.2 do cuộc trò chuyện cung cấp.
- Đã chạy unit tests tại môi trường xây dựng: 85/85 PASS. Đây là kiểm thử logic, không chứng minh độ chính xác YOLO/OCR.
- **Chưa thể xác nhận app GUI, SQL Server và RTX 3050 hoạt động đầu cuối trên Windows của người dùng.** Chưa có video benchmark và ground truth. Không báo đã nghiệm thu toàn bộ.
- Chưa cung cấp model `models/helmet.pt`, `models/traffic_signs.pt` nên chức năng mũ/biển báo vẫn ở mức tích hợp tùy chọn, tắt mặc định. Không được trình bày như chức năng hoàn thiện.

## Thay đổi so với V32.2
1. Video preview hiển thị **số lượng track ổn định**, không đổi nhãn thống kê sang **lượt qua vạch** chỉ vì bật vạch đếm. Hai loại số liệu luôn độc lập.
2. JSON thống kê video bổ sung `total_vehicles`, `total_people`, `license_plates`, `readable_plates_count`. Biển số chỉ xuất nếu OCR đã có bản ghi ổn định (không sinh giả).
3. Excel video bổ sung cột tổng số xe/người trên Tổng quan và sheet **Biển số** theo Track ID.
4. Thêm `CHECK_AND_RUN.bat` hỗ trợ kiểm tra và chạy lại sau khi cài môi trường.
5. Thêm unit tests `test_v33_demo_reporting.py`.
6. Kèm kịch bản thuyết trình cá nhân, demo và 31 câu hỏi giảng viên.

## Chạy trên Windows 11 (PowerShell)
1. Giải nén ZIP, mở thư mục **YOLO_Traffic_V33_DEMO**, nơi chứa `RUN_APP.bat` và `main.py`.
2. Lần đầu cài: ` .\SETUP_WINDOWS.bat ` (Python 3.11 cần cài sẵn).
3. Các lần sau: ` .\RUN_APP.bat `.
4. Gộp kiểm tra + chạy: ` .\CHECK_AND_RUN.bat `.
5. Kiểm tra GPU: ` .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__,torch.cuda.is_available())" `.
6. Chạy unit tests: ` .\.venv\Scripts\python.exe -m unittest discover -p "test_*.py" `.

## Phạm vi demo an toàn
- Ảnh: nhận diện lớp COCO đã hỗ trợ và vạch đường OpenCV.
- Video: tracking và thống kê từng loại xe/người; xuất `_thong_ke.json`, `_thong_ke.csv`, `_thong_ke.xlsx` cạnh video kết quả trong `outputs`.
- Biển số: có kết quả đọc thực tế thì mới có sheet/record; chấp nhận trống hoặc `Không đọc được`.
- SQL Server: chỉ lưu khi kết nối thành công; truy cập bảng `detections`, `detection_details`, `license_plate_events` theo database cấu hình.
- Nghi vấn chở nhiều người: thuật toán heuristic, **không kết luận vi phạm**.

## Lưu ý khi đo sai số
`python tools/evaluate_video_counts.py outputs/<ten_video>_thong_ke.json mau_doi_chieu_so_xe.csv`
Sửa CSV bằng thống kê đếm thủ công; công cụ đo sai số đếm MAE theo lớp, không đo mAP/Precision/Recall. Video có cảnh mất track có thể đếm trùng.
