# CHANGELOG V13 — ANPR + Lane Pro

- Thêm `app/lane.py` nhận diện biên làn, vạch ngang/dừng và vạch qua đường bằng OpenCV nhẹ.
- Thêm switch **Nhận diện vạch / làn đường** trên giao diện.
- Lane chạy theo stride để hạn chế giảm FPS video/camera.
- ANPR thêm geometry score để tránh đọc biển nằm sai vùng box xe.
- ANPR thêm perspective rectification trước deskew/OCR.
- ANPR ràng buộc cấu trúc biển theo loại xe; ô tô không nhận pattern kiểu xe máy như `12G4-280.43`.
- Mỗi biển số ổn định chỉ được gán cho một Track ID có evidence mạnh nhất.
- Tăng ngưỡng OCR ảnh tĩnh và giữ multi-frame voting cho video/camera.
- Báo cáo PRO đổi nhãn V13.
- Bộ kiểm thử offline mở rộng cho ANPR association + lane marking.
