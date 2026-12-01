# YOLO Traffic Manager HP V46 — Accuracy-first / Full Source (22-11-2026)

**Ưu tiên:** nâng cấp phần mềm trước; tạm thời **chưa làm PPT/kịch bản**. Bản V46 kế thừa toàn bộ V44 + V45 và gom lại thành **một gói** để tránh tải từng bản vá. Đây là nâng cấp *mã nguồn và độ tin cậy kết luận*, **không phải model đã được huấn luyện đạt Accuracy cao hơn**.

## Đã sửa và kiểm thử bằng mã nguồn

1. **Quét nhiều biển trên ảnh độ phân giải cao:** giữ cơ chế V45 quét full frame và tối đa 4 tile có chồng lấn khi cần, rồi ghép box về tọa độ gốc, khử trùng trước ghép xe–biển 1:1. Yêu cầu có model phát hiện biển số thật.
2. **Quét nhiều xe qua video:** V46 sắp lịch OCR công bằng dựa vào số lần thử và thời gian thử gần nhất cho từng Track ID, thay vì chỉ ưu tiên xe lớn/ảnh sắc nét. Một frame vẫn có hạn mức OCR để bảo vệ FPS và RAM; kết quả nhiều xe được tổng hợp qua nhiều frame. Hai luồng video/camera được cập nhật như nhau.
3. **Mũ bảo hiểm vs. nón che nắng:** model **chỉ hai nhãn** `helmet/no_helmet` nay bị giới hạn về mặt kết luận: trả về `unknown` thay vì phát biểu chắc chắn mũ bảo hiểm hoặc đầu trần khi chưa phân biệt được nón vải. Chỉ model có ba nhãn phù hợp `helmet`, `sun_hat`, `no_helmet` mới được phép xuất các nhóm đó. Có ba nhãn **chưa phải bằng chứng accuracy**; vẫn cần kiểm thử tập thực tế. Bản vá không chứa weights 3 lớp; muốn nhận diện thật phải huấn luyện/kiểm chứng model chuyên dụng.
4. **Đánh giá từ dữ liệu thật:** `python -m tools.evaluate_v46 gt_predictions.csv` đọc ảnh đã gán nhãn bởi người, xuất headwear confusion, F1, tỉ lệ OCR đọc đúng toàn chuỗi, nhận diện nhiều biển trên một ảnh và tỉ lệ phân loại màu. Không tạo dataset giả, không tự điền mAP.
5. **Hồi quy:** đã thử 164 bài unit test offline, gồm 5 bài mới cho V46. Đây là kiểm thử logic; KHÔNG phải benchmark model hoặc kiểm thử GPU Windows.

## CÀI ĐẶT AN TOÀN VÀ KHÔNG TẢI NHIỀU LẦN

**Khuyên dùng (giữ máy V44/V45 hiện tại và toàn bộ model):**

1. Đóng phần mềm. Sao lưu cả thư mục V44/V45 và CSDL SQL (nếu quan trọng).
2. Giải nén `YOLO_HP_V46_ACCURACY_COMPLETE.zip` tại nơi khác, ví dụ `Downloads`.
3. Mở PowerShell trong **thư mục V44 hoặc V45 hiện đang chạy**. Chạy:

```powershell
& "$HOME\Downloads\YOLO_HP_V46_ACCURACY_COMPLETE\UPGRADE_EXISTING_V44_V45.ps1" -TargetDir (Get-Location).Path
```

Nếu thư mục ZIP được giải nén ở vị trí khác, sửa đường dẫn bên trái. Script có kiểm tra phiên bản tương thích, sao lưu mã nguồn `V46_BACKUP_...`, kiểm thử và tự phục hồi khi kiểm thử lỗi. Không xóa/không sửa `models/`, `.venv/`, `config.ini` (bao gồm SQL), `outputs/` hoặc dữ liệu SQL Server.

4. Chạy:

```powershell
.\.venv\Scripts\python.exe -m tools.v45_readiness
# Chỉ nếu weights từ nguồn tin cậy, vì .pt có nguy cơ mã Python khi load:
.\.venv\Scripts\python.exe -m tools.v45_readiness --inspect-weights
.\RUN_APP.bat
```

**Cài mới:** Thư mục V46 đi kèm toàn bộ source, có `SETUP_V44_AND_RUN.ps1`. Giải nén riêng; chạy `pwsh -File .\SETUP_V44_AND_RUN.ps1`. Việc cài mới có thể cần Internet và tải model; *không* được chép đè SQL, `config.ini` hay weights cũ nếu cần giữ kết quả.

## ĐỂ TĂNG ACCURACY THẬT

- Gắn **model ba nhãn được fine-tune** sau khi kiểm tra confusion matrix và benchmark trên tập test tách theo camera. Ảnh chụp có nón vải, mũ bảo hiểm kín, mũ 3/4, mũ nửa đầu, che khuất, góc nghiêng và nhiều người cùng xe.
- Với biển số: dữ liệu phải thấy được **biển xe thật** (ảnh nhìn đầu xe máy không thể nhìn thấy biển gắn phía sau). Bổ sung ảnh 2–5 biển trở lên, biển hai dòng, biển trắng/vàng/xanh/đỏ, biển nhỏ và che khuất. Bảng nhãn ảnh nên có `image_id,headwear_gt,headwear_pred,plate_gt,plate_pred,color_gt,color_pred` (mỗi hàng một đối tượng/biển có thật). Không đưa biển số thật của người dân vào dữ liệu chia sẻ công khai nếu chưa ẩn thông tin phù hợp.
- Không nâng confidence, không đánh giá theo số box nhìn đẹp; chỉ nghiệm thu sau khi so sánh cùng tập test V44/V46 (Precision, Recall, F1, mAP cho detection, exact-match cho OCR, màu biển, FPS, sai số đếm).

## KIỂM TRA CÒN THIẾU

- **Chưa có** model ba lớp mũ/nón và bộ test gán nhãn được cung cấp trong ZIP. Không bảo đảm đã sửa hết nhầm lẫn mũ/nón.
- **Chưa có** dữ liệu đã gán nhãn để chứng minh tăng recall/accuracy multi-plate; V46 thay đổi cơ chế cấp lượt OCR và giới hạn nhận nhầm.
- **Chưa chạy** GPU, webcam, SQL trên máy Windows của người dùng.
- Biển báo VN vẫn giới hạn đúng những class model thực có; không tuyên bố toàn bộ loại biển Việt Nam.

Giữ bản V44/V45 sao lưu đến khi V46 vượt bài kiểm thử thật trên máy.
