# V30.1 – Tăng tốc xử lý ảnh tĩnh trên CPU

## Vì sao chậm?
Ảnh chụp máy người dùng đứng ở `Đang đọc biển số 0/4...`: bộ phát hiện xe đã chạy, ANPR đang quét từng xe. Khi CUDA=False, mỗi xe có thể qua nhiều vùng biển số và nhiều lượt EasyOCR.

## Thay đổi thực tế
- `image_anpr_max_vehicles_cpu`: 5 → 2 (chọn 2 xe có vùng phát hiện lớn và confidence tốt nhất).
- `cpu_image_size`: 960 → 800 (giảm tải suy luận trên CPU; có thể giảm chất lượng với vật thể nhỏ).
- `anpr_max_candidates_cpu=2`: giảm số vùng ứng viên OCR/xe khi chạy chế độ nhanh CPU.
- `anpr_early_accept_cpu=yes`: không OCR thêm biến thể nếu đã có biển hợp lệ với confidence >= 0.78.
- Cho phép sửa cấu hình để quét kỹ khi cần; giữ nguyên chế độ GPU và OCR high-accuracy.

## Sử dụng
1. Sao lưu thư mục V30 đang dùng. Giải nén ZIP V30.1 vào một thư mục MỚI.
2. Chạy `RUN_APP.bat` (cần cài thư viện nếu môi trường mới).
3. Đầu tiên thử chỉ phát hiện xe/người bằng cách tắt `Nhận diện biển số + màu biển`.
4. Sau đó bật ANPR và thử ảnh biển số lớn, rõ. Quan sát thời gian và kết quả.
5. Nếu cần đọc toàn bộ 4–5 xe: `image_anpr_max_vehicles_cpu=5`, `anpr_max_candidates_cpu=4`, `cpu_image_size=960`, rồi mở lại app.

## Giới hạn
- Không có benchmark thời gian/độ chính xác thực tế trên Windows/GPU NVIDIA trong môi trường tạo bản sửa.
- Các giới hạn quét nhanh có thể bỏ sót biển số của xe nằm ngoài top 2 hoặc có biển số khó đọc. Không cam kết tốc độ cụ thể.
- Khắc phục lâu dài: kiểm tra `nvidia-smi`, cài bản PyTorch CUDA đúng trong chính môi trường mà RUN_APP.bat sử dụng.
