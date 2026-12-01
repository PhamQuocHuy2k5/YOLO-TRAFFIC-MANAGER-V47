# YOLO TRAFFIC MANAGER HP — V42 SMART RECOGNITION

**Nguồn:** V41 Recognition (bản mã nguồn đầy đủ), chỉnh sửa bảo toàn GUI HP, YOLO11, BoT-SORT, ANPR, OCR, mũ bảo hiểm, SQL Server, báo cáo và benchmark.

## Những thay đổi có mã nguồn và có kiểm thử

1. **Ảnh thiếu sáng / tương phản thấp (ảnh tĩnh):** `app/smart_preprocess.py` phân tích độ sáng, dải tương phản và chi tiết, chỉ tạo ảnh CLAHE theo kênh L + gamma nhẹ khi ảnh có đặc trưng phù hợp. `app/detector.py` suy luận thêm tối đa một lần trên ảnh cải thiện, gộp box với dự đoán ảnh gốc bằng bộ lọc hiện có. Hình gốc vẫn được dùng cho OCR, minh chứng và hiển thị. Không chạy thêm lượt tăng sáng mỗi frame video để tránh giảm FPS.
2. **Thống kê video/camera:** lọc box **gần như giống hệt** (IoU >= 0.91, diện tích tương đương) giữa các lớp phương tiện trước khi ghi TrackRecord, thống kê và sự kiện qua vạch. Không loại người ngồi trên xe, người khác ID hay hai xe chỉ chồng lấp một phần. Vì yêu cầu thận trọng, không coi tính năng này là phương pháp chống đếm trùng hoàn hảo.
3. **Ưu tiên OCR biển số:** trong số track cùng ngân sách, ưu tiên track ít lần thử và vùng xe tương đối sắc nét hơn, nhưng không bỏ qua vĩnh viễn xe bị mờ. Đây là *điểm ưu tiên hàng đợi*, không phải độ tin cậy AI. Việc xác nhận OCR bằng nhiều frame và regex vẫn như V41.
4. **Giữ nguyên ngưỡng confidence do YOLO/EasyOCR trả về**; không cộng điểm sắc nét/CLAHE vào % confidence và không tạo biển số giả.
5. **Cấu hình bật/tắt để A/B testing** (thiếu khóa trong `config.ini` cũ vẫn tự dùng mặc định, nên bản patch không đè cấu hình SQL):
   ```ini
   [app]
   smart_track_dedup_enabled = yes
   smart_anpr_priority_enabled = yes
   smart_image_retry_enabled = yes
   smart_image_max_pixels = 12000000
   ```

## Cài đặt bản patch (khuyên dùng nếu V41 đang chạy tốt)

- Đóng chương trình. Sao lưu `app/` và `config.ini` (không cần sao lưu `.venv`).
- Giải nén `HP_V42_Smart_Recognition_Patch.zip` vào **thư mục gốc đang chứa `main.py` và `RUN_APP.bat`**, chọn ghi đè `app/detector.py`, `app/config.py`. Bản vá có thêm `app/smart_preprocess.py`, file kiểm thử và hướng dẫn, **không chứa** `config.ini`, model, SQL hoặc dữ liệu.
- Mở PowerShell tại thư mục nguồn và chạy `./RUN_APP.bat` (Windows dùng `.\RUN_APP.bat`).
- Chạy `.\RUN_TEST_V42.bat` để kiểm tra code. Dòng test PASS không phải là mAP / Precision AI.

## Cài đặt bản đầy đủ

- Giải nén `YOLO_HP_V42_Smart_Recognition_Full.zip` sang thư mục riêng, lần đầu chạy `.\SETUP_WINDOWS.bat`, sau đó `.\RUN_APP.bat`.
- Bản đầy đủ không đóng gói các file `.pt` hoặc `.venv` cũ. Có thể sao chép **trọng số có nguồn hợp lệ** vào `models/` và kiểm tra CUDA bằng Python.
- Nếu đang có dữ liệu SQL cũ, **không chạy lại lệnh xóa database**. Kiểm tra server/instance trong `config.ini` của bản đầy đủ.

## Nghiệm thu thực tế bắt buộc trước khi báo cáo

- Ảnh 3 xe tải, ảnh tối, ảnh chụp ban ngày: chạy V41 và V42 với cùng model, ngưỡng, nguồn; đối chiếu nhãn từng xe và số lượng nhận diện thủ công.
- Video 30–60 giây: so số track duy nhất, số lượt qua vạch và FPS với dữ liệu kiểm đếm tay. Hai xe bị che hoàn toàn vẫn có thể bị tracker nhầm ID.
- ANPR: dùng **biển có thật và rõ**, đánh giá tỷ lệ phát hiện biển và exact-match OCR; tránh xác nhận biển OCR có độ tin cậy thấp. Mô hình phát hiện biển chuyên dụng chưa có thì cải tiến xếp hàng không thể tự khắc phục.
- Mũ bảo hiểm: cần `models/helmet.pt` với nhãn `helmet` và `no_helmet` phù hợp và dữ liệu nhiều kiểu mũ tại Việt Nam; V42 **không huấn luyện** hoặc thay trọng số model mới.
- Đánh giá mAP/Precision/Recall trên tập gán nhãn độc lập; không lấy unit test làm AI accuracy.

## Kiểm thử offline

- `python -m unittest discover -p "test_v*.py" -q`: **134 bài đạt** trong môi trường kiểm thử này (122 cũ + 12 mới).
- `python -m compileall -q app benchmark`: thành công.
- Chưa chạy AI đầu-cuối trên Windows/RTX 3050 vì môi trường phát triển không có Ultralytics, model, camera, CUDA hoặc SQL Server. Vì vậy chưa có số liệu % tăng độ chính xác, FPS hoặc OCR thực nghiệm.

**Khôi phục:** chép lại `app/detector.py`, `app/config.py` đã sao lưu và xóa `app/smart_preprocess.py`; hoặc tắt 3 tùy chọn `smart_*_enabled = no` trong `[app]` (tùy chọn `smart_image_max_pixels` không cần đổi).
