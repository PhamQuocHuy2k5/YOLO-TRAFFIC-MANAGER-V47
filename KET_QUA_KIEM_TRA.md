# Biên bản kiểm tra – HP UI

## Kiểm tra đã làm
- Giải nén gói HP trước nâng cấp: 106/106 mục, CRC hợp lệ.
- Kiểm tra `models`: không có trọng số YOLO biển báo/helmet chuyên dụng.
- Biên dịch Python: `compileall app tools` đạt.
- Unit test: 92/92 đạt, gồm 4 ca mới cho nhãn phương pháp, tắt biển báo, người/xe/qua vạch/biển số, lời tổng kết.
- Báo cáo được xuất bằng dữ liệu kiểm thử và các tổng được đối chiếu JSON/CSV/XLSX.

## Không được kết luận từ kết quả này
- Không có chỉ số Precision/Recall/mAP/FPS thực nghiệm từ video đã gán nhãn.
- Không chạy được môi trường Windows/CustomTkinter/Ultralytics/EasyOCR/pyodbc/RTX 3050 trong phiên kiểm tra này.
- Không xác nhận thời gian xử lý, OCR hoặc SQL Server thực tế.

## Nghiệm thu trên máy người dùng
Chạy `KIEM_TRA_DEMO.bat`, thử 3 video ngắn có kiểm đếm thủ công, ít nhất một ảnh biển số rõ, một video tối/che khuất. Kiểm tra trường hợp dừng giữa chừng, các file trong `outputs`, SQL Server, và CUDA.
