# YOLO TRAFFIC MANAGER HP V43 — NÂNG CẤP ANPR ĐA BIỂN SỐ & NHẬN DIỆN MŨ

> **Bản vá kỹ thuật từ mã nguồn V42 (21-11-2026); chưa có phép đo đầu-cuối trên GPU/Windows và chưa công bố tăng accuracy.**

## Thay đổi có mã nguồn

| Mục tiêu | Thay đổi V43 | Giới hạn bắt buộc |
|---|---|---|
| Nhiều biển số trong **một ảnh** | Quét một lượt toàn ảnh bằng model biển số hiện có; gán mỗi vùng biển với **một** vehicle box theo điều kiện hình học. Nếu không khớp, thử OCR từng xe theo luồng V42. | Phải có `vn_license_plate.pt` hoặc model plate khác đáng tin cậy. Không nhận dạng toàn bộ biển khi vật thể quá nhỏ/che khuất. |
| Màu nền biển | Thử phân loại **trắng / vàng / xanh / đỏ** dựa trên HSV cả vùng trong và viền, áp điều kiện ưu thế; trả **Không xác định** nếu mơ hồ. | Heuristic, phải đánh giá trên biển có nhãn, ánh sáng thực tế; không suy ra danh tính/nhóm chủ phương tiện từ màu. |
| OCR không đạt nhưng có màu nền | Ảnh: vẫn hiển thị `Màu biển: ... | Chưa đọc được ký tự`. Video: cần >=2 quan sát màu nhất quán của **cùng track**; không gán chuỗi OCR nếu chưa được kiểm chứng. | `plate_text` rỗng và `ocr_confidence=0` cho color-only, không tính vào `accepted OCR`. |
| Mũ bảo hiểm / nón thường che nắng | Pipeline chấp nhận class `sun_hat` (hoặc nhãn tương đương) **nếu model được huấn luyện và xuất metadata class đó**; khi xuất hiện nón thường, hiển thị riêng và không kết luận vi phạm. | Model 2 lớp `helmet` / `no_helmet` **KHÔNG thể phân biệt đáng tin cậy** nón thường với mũ bảo hiểm. Phải fine-tune 3 class trước. |
| Kiểm chứng | Thêm unit test và công cụ đọc CSV ground-truth để tính Precision, Recall, F1, exact-match OCR, CER, màu biển, nhiều biển trong một ảnh. | Không tạo accuracy/mAP từ confidence. Mẫu CSV ban đầu không có dữ liệu thực nghiệm. |

## Trạng thái kiểm thử

- Python compileall: PASS.
- Bộ kiểm thử hồi quy chạy trong môi trường không có Ultralytics/model thật, dùng stub cho import: **147/147 PASS** (gồm 13 test V43).
- **Chưa kiểm thử end-to-end** trên Windows, GPU NVIDIA, camera, video đông xe và tập có nhãn. Do đó không tuyên bố "AI chính xác 95%", FPS cao hơn, hoặc thay đổi mAP.

## Cài đặt patch, không mất dữ liệu

1. **Đóng ứng dụng** và giữ nguyên ZIP V42 hiện có để khôi phục.
2. Giải nén `YOLO_V43_ACCURACY_PATCH.zip` ra một thư mục riêng. Không di chuyển/ghi đè database SQL, `.venv`, `models/*.pt`, `config.ini`.
3. Trong **PowerShell mở tại thư mục V42 đang chạy** (chứa `main.py`), gọi:

   ```powershell
   & "C:\DUONG_DAN_GIAI_NEN_PATCH\INSTALL_V43_PATCH.ps1" -ProjectPath (Get-Location).Path
   ```

4. Lệnh tạo bản sao lưu `V43_BACKUP_yyyyMMdd_HHmmss` ngay trong thư mục V42, rồi chép đúng các file sửa đổi.
5. Mở lại bằng `./RUN_APP.bat`. Trong GUI, kiểm tra ảnh có 2–5 biển số rõ, kiểm tra ảnh nón thường và video camera. Nếu lỗi, phục hồi file từ thư mục backup.

### Cấu hình **tùy chọn** (giữ nguyên SQL cũ)

Thêm ba dòng bên dưới vào `[app]` của `config.ini` nếu muốn đổi mặc định:

```ini
anpr_global_multi_enabled = yes
anpr_global_plate_size = 1280
anpr_global_max_plates = 40
```

Mặc định V43 bật quét nhiều biển cho **ảnh tĩnh có ít nhất hai xe**, không bắt buộc quét toàn frame mỗi frame video (tránh tụt FPS). Tắt nhanh bằng `anpr_global_multi_enabled = no`.

## Muốn phân biệt mũ bảo hiểm và nón che nắng thực sự: CẦN MODEL 3 CLASS

Lớp bắt buộc trong dataset YOLO:

- `helmet`: **mũ bảo hiểm đi xe máy**, bao gồm mũ nửa đầu, 3/4 và full-face. Không gán nhãn cho nón lưỡi trai.
- `no_helmet`: **đầu không đội mũ/đồ đội đầu**; crop vùng đầu, không dùng class này cho nón che nắng.
- `sun_hat`: **nón/mũ thông thường** (nón lưỡi trai, vành rộng, bucket, vải, cói…).

Các trường hợp mờ, che khuất, ảnh quá nhỏ nên đánh giá "không xác định"; không tự gán nhãn sai để ép mô hình đoán. Bộ dữ liệu phải có ảnh Việt Nam, nhiều góc nhìn, ban ngày/tối, người đội khẩu trang/áo chống nắng, người ngồi sát nhau. Chia tập **theo video/chuyến/đối tượng**, không chia các frame kề nhau sang train/test. Kiểm tra license và quyền sử dụng dữ liệu.

Ví dụ chuẩn bị `datasets/headwear_v43.yaml` (sửa đường dẫn đến dữ liệu thật):

```yaml
path: C:/DUONG_DAN/DATASET_HEADWEAR_V43
train: images/train
val: images/val
test: images/test
names:
  0: helmet
  1: no_helmet
  2: sun_hat
```

Sau khi **đã gán nhãn đúng**, chạy:

```powershell
.\.venv\Scripts\python.exe training\train.py audit --task headwear --data datasets\headwear_v43.yaml
.\.venv\Scripts\python.exe training\train.py train --task headwear --data datasets\headwear_v43.yaml --weights yolo11s.pt --epochs 80 --imgsz 832 --batch 4 --device 0
.\.venv\Scripts\python.exe training\train.py val --task headwear --data datasets\headwear_v43.yaml --weights training\runs\headwear\weights\best.pt --imgsz 832 --device 0
```

Đường dẫn `best.pt` có thể khác nếu đã có run cùng tên. Chỉ khi **đã kiểm chứng kết quả trên test**, cài trọng số vào `models/helmet.pt`:

```powershell
.\.venv\Scripts\python.exe training\deploy.py --task headwear --weights training\runs\headwear\weights\best.pt --confirmed-evaluated
```

Không bắt buộc train nếu có sẵn model **đúng ba nhãn**, có license và đã được đánh giá tốt trên ảnh Việt Nam. Không tự động tải hoặc thay file `.pt` của bạn.

## Đánh giá định lượng V43 (không tự đặt con số)

1. Sử dụng `docs/V43_EVALUATION_TEMPLATE.csv` với các cột `image_id,task,gt,pred`.
2. Gán nhãn thủ công từng ảnh/biển và điền dự đoán chạy trên **đúng model/threshold**; cho phép nhiệm vụ `headwear`, `plate_color`, `plate_text`. Ví dụ một ảnh có 3 biển → ba dòng cùng `image_id` cho `plate_text`.
3. Chạy khi CSV **đã có nhãn thật**:

```powershell
.\.venv\Scripts\python.exe tools\evaluate_v43_accuracy.py --csv DUONG_DAN\nhan_thuc_te.csv --out results\v43_evaluation.json
```

4. So sánh V42 vs V43 trên **cùng ảnh/video**, ghi thêm thời gian, FPS, số trường hợp `Không xác định`, sai gán người–xe, số biển đúng toàn chuỗi, lỗi mũ thường bị nhầm mũ bảo hiểm. Để đánh giá detector mAP cần bounding-box ground truth và `training/train.py val` riêng.

**V43 chỉ là nền tảng code. Mục tiêu tăng độ chính xác cần dữ liệu có nhãn và kiểm thử phần cứng thực tế.**
