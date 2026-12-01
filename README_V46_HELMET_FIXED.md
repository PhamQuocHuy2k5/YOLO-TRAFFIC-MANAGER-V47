# YOLO Traffic Manager HP V46 — Full source, restored helmet candidates

**Gói V46 đã tích hợp trực tiếp 2 thay đổi hồi quy:**

1. **Trang Nhận diện** có công tắc `Mũ bảo hiểm / nón che nắng`, đồng bộ với Trang chủ.
2. Với model nhị phân `helmet/no_helmet`, dự đoán dương tính được hiển thị **`Nghi có mũ`** cùng confidence, thay vì bị ẩn. Dự đoán âm tính vẫn **không xác định**, không tự suy ra vi phạm. Model thực sự có ba nhãn tường minh giữ cách hiển thị ban đầu.

Các module V46 khác (YOLO, multi-plate ANPR, phân tích màu biển, OCR video, vạch/làn, đếm, biển báo, SQL Server, xuất báo cáo) được giữ nguyên mã nguồn.

## Cập nhật thư mục V46 đang chạy (không cần cài lại)

Đóng phần mềm. Từ thư mục mới giải nén, chạy:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\NANG_CAP_V46_DANG_CHAY.ps1 -TargetDir "DUONG_DAN_DU_AN_V46_CU"
```

Công cụ chỉ thay `app/gui.py`, `app/detector.py`, `app/violation_engine.py` và bổ sung bài test, có sao lưu và rollback khi kiểm thử thất bại. Không thay model, `.venv`, `config.ini` hoặc SQL.

## Cài mới / sử dụng

1. Giải nén vào một thư mục riêng. **Mở Terminal ở thư mục có `main.py`**.
2. Nếu máy đã cài Python và `.venv` trong thư mục này: `./RUN_APP.bat`. Nếu chưa, dùng `CAI_V46_VA_CHAY.ps1`.
3. Nếu model còn nằm ở bản cũ, chạy `LAY_MODELS_TU_BAN_CU.ps1 -OldProjectPath '<duong-dan-cu>'` để sao chép **không ghi đè** các trọng số sẵn có.
4. Mở ứng dụng → Trang chủ hoặc Nhận diện → bật **Mũ bảo hiểm / nón che nắng** → Kiểm tra → chạy lại ảnh.

**Cần model** `models/helmet.pt` từ nguồn đáng tin cậy, file ZIP mã nguồn này **không chứa model nhị phân/ba lớp đã huấn luyện**. Ngoài ra các model xe, biển số, biển báo có thể cần cài/chép riêng. Tên `.pt` khớp không chứng minh đúng nhãn hoặc accuracy. Không tải trọng số `.pt` không rõ nguồn.

### Giới hạn đã xác nhận
- `Nghi có mũ` là **dự đoán tạm**: nón che nắng có thể bị nhầm với mũ bảo hiểm.
- Chưa bổ sung model phân biệt đủ **mũ bảo hiểm / nón thường / không đội mũ** được huấn luyện và đánh giá.
- Không có dữ liệu đủ để khẳng định accuracy đã tăng; cần đánh giá trên ảnh Việt Nam có nhãn.
- Cần kiểm thử GUI, SQL, CUDA trên máy Windows thực tế.

### Kiểm thử không cần trọng số
`python -m unittest test_v46_accuracy_logic test_v46_helmet_restore -v`

Nên giữ thư mục cũ làm bản dự phòng và sao lưu dữ liệu SQL riêng trước khi thay đổi bất kỳ cài đặt nào.
