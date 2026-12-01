# BÁO CÁO KIỂM THỬ – FINAL DEMO

Ngày kiểm tra: 23/11/2026. Nguồn: gói `YOLO_HP_V47_FINAL_DEMO_CHECKED.zip` được lấy trực tiếp từ cuộc trò chuyện.

## Thay đổi đã thực hiện trên mã nguồn

1. **Model**: công cụ `tools/install_demo_models.py` tải có điều kiện checkpoint COCO YOLO11 chính thức, checkpoint phát hiện biển số Việt Nam và mũ 2 lớp từ các nguồn được nêu, tránh ghi đè checkpoint hiện có; kiểm tra SHA-256 công bố đối với model biển số VN và mũ.
2. **Khả năng phát hiện**: model biển số VN được đặt đúng `models/vn_license_plate.pt` mà `PlateRecognizer` đang ưu tiên, tránh phụ thuộc vào fallback không chuyên biệt cho Việt Nam; YOLO11 được đặt vào đúng `yolo11s.pt` của config.
3. **Chống hồi quy**: model mũ không tồn tại, không nạp được hoặc suy luận lỗi sẽ được ghi trong analytics và bỏ qua mô-đun tùy chọn; không được làm chết toàn bộ tác vụ ảnh/video. Model điện thoại tùy chọn cũng ngừng an toàn nếu suy luận lỗi.
4. **Cài đặt**: `BAT_DAU_1_LAN.cmd` khởi động từ vị trí thật của ZIP đã giải nén, tạo Python env, cài requirements, thử tải weights, chạy kiểm thử, ghi nhận tình trạng CUDA/SQL/model và chạy GUI.
5. **Kiểm chứng**: `tools/smoke_models.py` chỉ nạp checkpoint đúng checksum đã tải trong lượt cài; xuất kết quả của suy luận trên ảnh trống, không giả gọi đây là metric recognition accuracy.
6. **SQL**: `tools/preflight_runtime.py --sql` kiểm tra `SELECT 1` đọc-only và ghi lỗi rõ ràng; không cập nhật dữ liệu thật.
7. **Mũ**: chủ động bật công tắc trong `config.ini` của gói demo, nhưng khi thiếu model thì bỏ qua và cảnh báo; các kết luận loại nón vẫn thận trọng. Các test cũ được cập nhật phù hợp với hành vi mới.

## Phạm vi kiểm tra thực hiện ở môi trường đóng gói

- `python -m compileall -q app tools training main.py`: **PASS**.
- `python -m unittest discover -p 'test_*.py' -q`: **203/203 PASS**. Các test gồm kiểm tra logic, dữ liệu giả lập, không đo accuracy thật.
- Test kiểm tra file tải: từ chối checkpoint thiếu/corrupt/SHA sai; không ghi đè checkpoint cũ; kiểm tra đặt file đúng nơi.
- Check checksum của model: chỉ được **thực thi tại máy của người dùng khi có Internet**. Môi trường đóng gói hiện không phân giải host nguồn Hugging Face, vì vậy weights **chưa được tải và chưa chạy suy luận thật**.
- PowerShell 5/7, GUI Windows, CUDA NVIDIA, kết nối SQL Server trên thiết bị đích: **CHƯA KIỂM THỬ**. Không thể kết luận đã hoạt động cho đến khi script chạy trên thiết bị thật.
- Không có bộ ảnh gán nhãn test riêng ở đây: **không có số liệu tăng/giảm tỷ lệ nhận diện**. Giá trị metric trên card nguồn là tự công bố của tác giả nguồn, không phải kết quả của dự án này.

## Bảng nghiệm thu trung thực

| Chức năng | Tình trạng |
|---|---|
| Xe/người, lane/vạch, tracking, xuất báo cáo/SQL | Mã nguồn & test hồi quy được giữ; Windows/GPU/SQL chưa nghiệm thu |
| Biển số nhiều xe và OCR nhiều biến thể, màu nền | Có logic từ V47; bổ sung đường tải model vùng biển số VN có checksum; chưa chứng minh accuracy thật |
| Mũ bảo hiểm nhị phân | Đã có đường tải tự động + xử lý thiếu model; chưa kiểm định với ảnh thực tế |
| Nón che nắng khác mũ bảo hiểm | Chưa có model 3 lớp kiểm chứng; **không hoàn thành yêu cầu độ chính xác này** |
| Dùng điện thoại khi điều khiển xe | Có module tùy chọn, **chưa có weights, tắt mặc định** |
| Nhận diện biển báo | Đã bỏ khỏi giao diện người dùng; module cũ còn trong source để tương thích lịch sử, không kích hoạt mặc định |
| Khởi động một lệnh | Đã viết và kiểm tra cấu trúc file; chưa chạy trực tiếp Windows |
| Bộ cài offline hoàn toàn | **Không**: lần đầu cần Internet để tải thư viện và các checkpoint |

## Rủi ro còn tồn tại

- Độ chính xác biển số và mũ phụ thuộc góc quay, số pixel, ánh sáng và mức mờ của đầu vào.
- Phát hiện vị trí biển số khác với OCR đọc đủ ký tự; không thể khôi phục các ký tự đã mất hết thông tin.
- Model 2 lớp không đủ để phân biệt nón thường với mũ bảo hiểm; đừng khẳng định đạt nghiệm thu 3 lớp.
- Không có trọng số phone-use đáp ứng cả độ chính xác, nhãn chuyên biệt và giấy phép đã xác minh.
- File `.pt` PyTorch có rủi ro thực thi mã; nguồn, SHA và điều kiện sử dụng nằm trong `MODEL_SOURCES.md`.
