# V17 – Sửa lỗi độ tin cậy OCR và bảo toàn kết quả bất đồng bộ

Nguồn gốc: YOLO_Traffic_V16_UI_Thuan_Tien_De_Dung.zip. Đây là bản cập nhật tại chỗ, **không phải hệ thống đã fine-tune / đạt 100% accuracy**.

## Thay đổi thực tế
1. `app/anpr.py`: stable_text chọn trong các kết quả OCR thực sự quan sát được; không tạo biển số chưa xuất hiện bằng positional voting.
2. `app/anpr.py`: consensus_strength là tỷ trọng chính xác của chuỗi được chọn; supporting_reads chỉ đếm lần đọc trùng hoàn toàn.
3. `app/anpr.py` và `app/config.py`: mặc định không xác nhận từ đúng 1 frame có OCR-confidence cao; thêm cấu hình `anpr_allow_single_high_confidence = no` (người dùng có thể chủ động bật để đổi độ nhạy lấy tốc độ).
4. `app/anpr.py`: AsyncPlateWorker không ghi đè future đã hoàn tất nhưng chưa collect.
5. `test_v17_regression.py`: 5 kiểm thử hồi quy cho các trường hợp trên.

## Kết quả thử trong môi trường tạo bản ZIP
- `python test_v17_regression.py`: 5/5 PASS.
- `python -m compileall -q app`: PASS.
- `python quality_check.py`: 49 PASS, 1 FAIL liên quan phép so khớp chuỗi giao diện `width=112` từ V14; bản V16 dùng sidebar rộng hơn, không phải lỗi phát hiện AI.
- Chưa benchmark độ chính xác YOLO/OCR trên ảnh có ground truth, chưa kiểm thử camera Windows, GPU hoặc SQL Server.
- ZIP không chứa YOLO weights hay mô hình biển số đã fine-tune. Mô hình cần được tải/cài đặt theo README và tùy môi trường có thể cần kết nối mạng.

## Các bước cần làm để thực sự tăng độ chính xác
- Lập tập kiểm thử có nhãn gồm ảnh ngày/đêm, xe gần/xa, biển một/hai dòng, mờ/che khuất; phân chia train/validation/test theo camera hoặc video để tránh leakage.
- Đánh giá riêng mAP50-95 của detection, exact-match biển số, CER, IDF1/HOTA, FPS và độ trễ trước/sau mỗi thay đổi.
- Fine-tune YOLO chuyên phương tiện Việt Nam và detector biển số trên dữ liệu có quyền sử dụng; có thể thử OCR chuyên biển Việt Nam.
- Không công bố kết quả OCR không đủ bằng chứng; duy trì sửa lỗi thủ công và audit log.

## Lệnh Windows
```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_v17_regression.py
python quality_check.py
python main.py
```

## Công cụ huấn luyện (bổ sung)
- `training/train.py`: audit nhãn/ảnh, kiểm tra trùng byte giữa các tập, train và val trên test độc lập.
- `training/deploy.py`: chỉ triển khai mô hình đã được người dùng xác nhận đánh giá, có backup khi ghi đè.
- `training/README.md`: chuẩn bị dataset và lệnh PowerShell huấn luyện riêng phương tiện/biển số.
- Không có dataset trong ZIP nguồn; **chưa huấn luyện lại trọng số** và chưa có kết quả đo độ chính xác thực tế.
