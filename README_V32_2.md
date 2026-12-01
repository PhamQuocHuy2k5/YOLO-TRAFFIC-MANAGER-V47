# YOLO Traffic Manager V32.2 — bản cải tiến khả thi (12/11/2026)

## Thay đổi đã thực hiện trong mã nguồn

- Khắc phục lỗi xác định mũ bảo hiểm khi **hai người trên cùng một xe**, một người có mũ và người còn lại không: trạng thái được tính theo từng người trước rồi tổng hợp theo xe, thay vì gộp toàn xe thành `unknown`.
- Nếu cùng một người nhận đồng thời cả nhãn `helmet` và `no_helmet`, xem kết quả là không rõ, không đưa ra cảnh báo.
- Giảm khả năng ghép người đi bộ cạnh xe với người ngồi trên xe bằng điều kiện vị trí chân/người so với hộp xe.
- Chỉ cảnh báo xe từ 3 người nếu **ít nhất ba Track ID người giống nhau** được quan sát trong nhiều frame liên tiếp; không tích lũy ba người khác nhau đi ngang qua xe.
- Bổ sung 6 kiểm thử hồi quy mới, và `CHECK_READY.bat` để xác định thư viện, CUDA và trọng số thiếu; không tải model và không thay đổi thiết lập máy.

## Hướng dẫn Windows

1. Giải nén ZIP (không đè thư mục phiên bản đang hoạt động).
2. Mở PowerShell tại thư mục chứa `RUN_APP.bat`.
3. Nếu máy chưa có môi trường `.venv` cho bản mới, chạy `./SETUP_WINDOWS.bat` (PowerShell: `.\SETUP_WINDOWS.bat`).
4. Chạy `.\CHECK_READY.bat` để xem thiếu gì; chạy `.\RUN_APP.bat` để mở ứng dụng.
5. Sửa `config.ini`: `vehicle_only = no`, `violation_occupancy_enabled = yes` để thử chức năng chở nhiều người. Giữ `violation_helmet_enabled = no`, `traffic_sign_enabled = no` nếu chưa có model chuyên dụng được kiểm chứng.
6. Xem xuất kết quả `_nghi_van.json`, `_nghi_van.csv`, bảng video và ảnh minh chứng trong `outputs`.

## Đã kiểm thử

`python -m unittest discover -p "test_*.py" -q` → **83/83 đạt** trên môi trường phát triển Linux (kiểm thử logic); `python -m compileall` → không có lỗi cú pháp.

## Chưa thể xác nhận hoàn thiện

- Chưa có trọng số mũ bảo hiểm hoặc biển báo Việt Nam được xác minh về nguồn, giấy phép và nhãn nên **KHÔNG** tuyên bố chạy được hai chức năng này. Không cung cấp file `.pt` giả.
- Không được dùng logic vùng ảnh để kết luận hành vi trái pháp luật: tất cả chỉ là `nghi vấn - cần xác minh`.
- Chưa đo Precision, Recall, F1, MAE hay FPS trên video gắn nhãn; chưa test thực trên Windows/RTX 3050/SQL Server của người dùng.
- YOLO tracking vẫn có thể đổi/mất ID; xe đứng gần nhau, camera góc xa, người bị che khuất có thể làm sai số đếm.
- Vượt đèn đỏ, ngược chiều, sai làn chưa được cài đặt trong V32.2.

## Bài kiểm thử nên quay cho giảng viên

Video rõ xe máy 1, 2, 3 người; video có người đi bộ cạnh xe; video có hai người, một người đội mũ. Đối chiếu kết quả thực tế bằng bảng nhãn và đo sai số; không báo tỷ lệ chính xác nếu không có dữ liệu.
