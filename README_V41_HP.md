# YOLO Traffic Manager HP — V41

## Cập nhật từ V40 (khuyên dùng bản patch)
1. Đóng ứng dụng. Sao lưu thư mục V40 hoặc ít nhất thư mục app.
2. Giải nén HP_V41_Recognition_Patch.zip vào đúng thư mục chứa main.py và RUN_APP.bat, cho phép ghi đè các tệp trùng. Patch không chứa config.ini, SQL, models, outputs hoặc .venv.
3. Chạy RUN_APP.bat như cũ. Không cần setup lại; nếu thiếu helmet.pt thì chạy CAI_MODEL_MU_BAO_HIEM.bat. Các model đã tải được giữ nguyên.
4. Bản đầy đủ cần SETUP_WINDOWS.bat khi chưa có .venv. Nếu dùng thư mục mới, dữ liệu output cũ không tự chuyển. Không ghi đè database.

## Thay đổi mã nguồn
- Ảnh tĩnh: chế độ ANPR chất lượng cao mặc định, quét tối đa 20 xe đủ kích thước (ngân sách CUDA/CPU video giữ nguyên). Tắt bằng anpr_quality_image_mode = no trong [app]; giới hạn tùy chọn anpr_quality_image_limit = 20. CPU ảnh tĩnh có thể chậm hơn.
- Detector biển số: sử dụng tối thiểu 640px ở chế độ ảnh chất lượng cao; quét lại 62% vùng dưới xe nếu lượt đầu không có candidate. Quy đổi tọa độ đúng về crop gốc. OCR thêm biến thể ảnh gốc phóng lớn; giữ ngưỡng OCR và định dạng. Không giả định màu hoặc biển số chỉ từ tên xe. Màu đỏ là ước lượng HSV, không kết luận loại chủ sở hữu.
- Video/camera: ưu tiên track đủ điều kiện ít lần OCR hơn, bỏ track đang có job OCR và không vẽ biển chưa đạt xác nhận nhiều frame. Confidence xuất theo chuỗi được chọn, không phải chuỗi khác có điểm cao hơn; không cộng điểm hình học vào confidence model trained detector.
- Mũ bảo hiểm: suy luận toàn ảnh rồi retry vùng đầu chưa rõ (tối đa 12 ROI ảnh, 4 ROI mỗi mẫu video), dùng model chuyên dụng hiện có, không dùng màu quyết định. Ghép duy nhất người, mâu thuẫn/che khuất -> không xác định; đếm một người một lần trong ảnh. Video hiển thị kết quả tại frame suy luận, không vẽ lại box cũ. Cảnh báo vẫn chỉ là nghi vấn. Không mở rộng tính năng camera trong lần này.
- Nhãn tiếng Việt có dấu bằng Pillow + font hệ thống Windows, icon vector tự vẽ cho sáu lớp trên ảnh/video và bảng thống kê trang chủ; dự phòng không dấu nếu không tìm được font.
- Giữ giao diện HP, SQL, export, benchmark và logic đếm xe; biển báo vẫn tắt. Chưa thêm model mới hoặc fine-tune.

## Kiểm thử và giới hạn
133/133 unit test pass (bao gồm 9 test mới), compileall app/benchmark/tools pass trên Linux. Các test mới dùng fixture/mô hình giả để kiểm tra logic, không làm nguồn số liệu AI. Không có Ultralytics, EasyOCR, CustomTkinter, pyodbc, CUDA hoặc model trong môi trường kiểm thử; chưa chạy đầu cuối Windows, SQL hay benchmark. Không tuyên bố nâng được mAP, OCR accuracy, FPS. Mô hình heuristic fallback cũ vẫn tồn tại khi không tải được plate detector; nên dùng detector thật và đối chiếu biển nhận diện.

## Nghiệm thu trên máy thực
- Chọn lại ảnh 3 xe tải, bật biển số; kiểm tra số xe được quét và số chuỗi đọc được. Không đọc được không phải biển giả.
- Ảnh/video mũ nhiều loại/màu, có/không mũ, đầu bị che; bật mũ và xác minh bằng tay. ROI không thay thế huấn luyện trên tập Việt Nam.
- Video ngắn, kiểm tra Track ID, số xe/người và lượt qua vạch riêng; mở Excel/SQL. Kiểm tra độ trễ CPU/GPU.
- Benchmark từ V40 để so sánh detection phương tiện trên cùng dataset có nhãn. Không suy ra mAP mũ hoặc OCR từ mAP phương tiện. Với OCR dùng exact-match trên biển có nhãn; với helmet dùng dataset bounding box có hai lớp rõ ràng.
