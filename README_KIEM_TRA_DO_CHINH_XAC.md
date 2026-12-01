# YOLO Traffic Manager HP – Sửa lỗi lọc box và hướng dẫn đánh giá

## Thay đổi xác minh được
- `app/detector.py`: khi hợp nhất phát hiện nhiều tile/full-frame, **không loại box `person` chỉ vì chồng lấp box phương tiện**. Đây là tình huống bình thường khi người đang lái xe máy. Vẫn giữ lọc box trùng cùng lớp và các nhãn phương tiện mâu thuẫn (car/truck).
- `test_v38_person_vehicle_overlap.py`: 4 bài hồi quy kiểm tra người/xe chồng nhau, lọc cùng lớp, lọc car/truck và bộ lọc cuối.
- Chạy `python -m unittest discover -p "test_*.py" -q`: 105/105 đạt trong môi trường kiểm thử mã nguồn.

## Không thể khẳng định tỷ lệ chính xác tăng bao nhiêu
Chưa có tập video/ảnh gắn nhãn thủ công để đo Precision/Recall/mAP, số xe đếm trùng hay số biển số đọc đúng. Sửa lỗi lọc box giúp giữ hai đối tượng hợp lệ trong trường hợp cụ thể, không chứng minh được mức tăng tổng thể trên mọi video. Model mũ bảo hiểm cần trọng số chuyên dụng và dữ liệu kiểm chứng, không được tự tạo kết quả.

## Nghiệm thu trên laptop
1. Giải nén vào thư mục mới và cài `SETUP_WINDOWS.bat` (chỉ lần đầu), sau đó `RUN_APP.bat`.
2. Chọn ít nhất 3 video, kiểm đếm thủ công ô tô/xe máy/xe tải/xe buýt/xe đạp/người; ghi nhãn theo video.
3. Chạy cùng video với bản cũ và bản mới, cùng cấu hình `config.ini`, model và máy.
4. So sánh số đếm theo lớp, sai số tuyệt đối, trường hợp mất box người khi ngồi xe, số biển đọc chính xác trên số biển có thể đọc được, và FPS.
5. Không thay đổi ngưỡng confidence hoặc model một cách tùy tiện; tối ưu theo bộ validation, đánh giá cuối trên test tách biệt.

**Trạng thái**: Đã kiểm tra cú pháp và unit tests. Chưa đo video thật trên RTX 3050, chưa nghiệm thu SQL / GUI trên Windows. `models/helmet.pt` chưa được đính kèm.
