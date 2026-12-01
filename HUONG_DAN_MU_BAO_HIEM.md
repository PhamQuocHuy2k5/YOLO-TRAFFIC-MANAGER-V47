# Nhận diện mũ bảo hiểm — tính năng AI tùy chọn

1. Chạy `SETUP_WINDOWS.bat` một lần khi mới cài.
2. Có Internet và tin cậy nguồn mô hình? Chạy `CAI_MODEL_MU_BAO_HIEM.bat` để lấy `models/helmet.pt`.
3. Trong trang chủ bật **Nhận diện mũ bảo hiểm (ảnh/video)** rồi nhấn bắt đầu. Tắt công tắc để dùng tất cả chức năng cũ mà không cần model.
4. Video: theo dõi người ngồi trên xe máy theo Track ID, lấy nhiều quan sát liên tiếp trước khi ghi một **nghi vấn**, lưu ảnh và CSV/JSON. Ảnh tĩnh: vẽ khung quanh đầu có/không có mũ khi model đã phát hiện và ghép được vào người; kết quả này cần xác minh, chưa có tracking trên ảnh.

**Nguồn model tùy chọn**: https://huggingface.co/iam-tsr/yolov8n-helmet-detection (model card ghi giấy phép MIT, metrics tự công bố, không phải benchmark của phần mềm). File model *không nằm trong ZIP*. Không tự động tải model khi mở app. Trọng số PyTorch là nguồn thực thi cần tin cậy; chỉ cài khi bạn đồng ý nguồn. Tác giả model không bảo đảm kết quả trên giao thông Việt Nam.

**Giới hạn**: Không xác định mũ ở người bị che khuất, ảnh quá nhỏ, người đi bộ không liên kết được với xe; một người đứng gần xe có thể bị ghép nhầm. Chưa có thước đo Precision/Recall trên video của bạn. Mọi cảnh báo là nghi vấn chờ xác minh, không tự động xác định vi phạm.

**Nếu không bật được**: xác nhận file `models/helmet.pt` có tồn tại, không phải file HTML, và checkpoint có cả hai lớp `helmet` + `no_helmet` (hoặc tương đương). Nếu thiếu model, để OFF vẫn chạy bình thường.
