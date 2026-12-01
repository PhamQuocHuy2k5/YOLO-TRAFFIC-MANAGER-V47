# V16 – Tối ưu khả năng sử dụng (trên mã nguồn V15)

## Đã thay đổi
- Menu điều hướng nền sáng và hiệu ứng hover có độ tương phản phù hợp, tránh nền tối gây khó đọc.
- Tăng độ rộng sidebar và giới hạn kích thước cửa sổ để thao tác thuận tiện hơn.
- Trang Nhận diện trình bày hướng dẫn 3 bước khi chưa chọn nguồn dữ liệu.
- Bổ sung 3 chế độ lọc phát hiện: **Nhạy** (0.35), **Cân bằng** (0.50), **Ít nhầm** (0.70). Chỉ thay ngưỡng tin cậy trước khi chạy; không sửa trọng số YOLO, không tự nhận là tăng accuracy.
- Trình bày rõ đổi ngưỡng lọc gây đánh đổi giữa bỏ sót và nhận nhầm.
- Giữ nguyên các module YOLO, OCR/ANPR, nhận diện làn, SQL Server và báo cáo.

## Lưu ý về độ chính xác
- Không thể xác định tỷ lệ chính xác mới nếu chưa có tập dữ liệu gán nhãn và đối chiếu Precision/Recall/mAP, độ chính xác OCR biển số theo các video thực tế.
- Có thể cần model nhận diện và ANPR được fine-tune trên camera và điều kiện giao thông sử dụng thật; điều chỉnh confidence đơn thuần không cải thiện năng lực của model.
- Với xe quá nhỏ, ảnh nhòe, thiếu sáng hoặc biển số bị che, tăng độ phân giải camera, chất lượng nguồn và bố trí góc chụp thường hữu ích hơn tăng ngưỡng.

## Kiểm thử
- Đã chạy compileall trên source Python, đọc config thành công. Không test camera, GPU, GUI hiển thị, kết nối SQL Server hoặc độ chính xác inference trong môi trường này.

## Chạy Windows
1. Giải nén ZIP.
2. Chạy SETUP_WINDOWS.bat (máy có Python phù hợp và mạng để tải thư viện / model).
3. Chạy RUN_APP.bat.
4. Vào Nhận diện, chọn một ảnh/video có ground truth để thử cả ba chế độ.
