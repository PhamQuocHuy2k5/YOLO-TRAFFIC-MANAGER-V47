# Báo cáo vá nhận diện mũ và model điện thoại – 23/11/2026

Nguồn: YOLO_TRAFFIC_MANAGER_V47_FULL_FIX_PY311.zip (bản chạy mới nhất trước báo lỗi ảnh).

## Lỗi ghi nhận từ ảnh người dùng
- `Nghi có mũ 72%` dù người dùng yêu cầu **Có mũ** cho bất cứ mũ/nón nào được phát hiện.
- Popup `Model điện thoại chưa sẵn sàng`, đường dẫn thiếu `models/phone_use.pt`.

## Thay đổi thực hiện
1. Ảnh tĩnh và video cùng sử dụng `headwear_display_label`. Hai nhãn dương tính `helmet` và `sun_hat` hiển thị **Có mũ** với confidence từ model, không đổi kết quả học của model.
2. Giữ trạng thái không xác định, không suy đoán người vi phạm khi model không đủ khả năng phân biệt đầu trần/mũ. Có mũ chỉ là phát hiện đồ đội đầu, **không khẳng định đã đội mũ bảo hiểm đạt chuẩn**.
3. `app/phone_use.py` bổ sung nhãn `USING_MOBILE` (normalized `using_mobile`) của ứng viên checkpoint công khai.
4. `tools/install_demo_models.py`: nguồn checkpoint điện thoại riêng, SHA256 công bố, chỉ tải khi người dùng chấp nhận rõ giấy phép chưa xác định và rủi ro PyTorch pickle.
5. `TU_DONG_KIEM_TRA_VA_CHAY.ps1`: hỗ trợ `-InstallPhoneDemo -AcceptPhoneUnknownLicense` (không thay đổi cách chạy cũ).
6. Giao diện tắt riêng module phone nếu model không nạp được, thông báo inline thay vì popup cản trở nhận diện xe/biển/mũ.
7. Thêm `test_final_headwear_phone_demo.py` và cập nhật bài test hiển thị đã lỗi thời.

## Đã kiểm tra trên môi trường đóng gói
- `python -m compileall -q app tools training main.py`: PASS.
- `python -m unittest discover -p 'test_*.py' -q`: 209/209 PASS (logic/mocked tests).
- Chưa tải được checkpoint do môi trường đóng gói không thể truy cập huggingface.co; ZIP **không chứa** model điện thoại.
- Chưa kiểm tra thực tế GUI Windows, GPU, SQL, ảnh/video thực. Không có cơ sở khẳng định phần trăm accuracy.

## Cài và chạy
- Mở `CAI_DIEN_THOAI_VA_CHAY.cmd`, đọc cảnh báo và chọn Y nếu đồng ý sử dụng model chưa công bố giấy phép cho bài học cá nhân.
- Hoặc chạy `TU_DONG_KIEM_TRA_VA_CHAY.ps1 -TryRecoverModels -InstallVerifiedModels -InstallPhoneDemo -AcceptPhoneUnknownLicense -ReadOnlySqlProbe` trong PowerShell, sau khi đã đọc điều kiện.
- Để chạy không cần điện thoại: nhấp `BAT_DAU_1_LAN.cmd`.

Model có `USING_MOBILE` không có nghĩa nhận diện chắc chắn người đang sử dụng điện thoại; kết quả chỉ **Nghi dùng điện thoại – cần xác minh** nếu ghép được người lái với xe.
