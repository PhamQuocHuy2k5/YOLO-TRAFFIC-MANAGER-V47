# YOLO Traffic Manager HP V47 — Accuracy + Phone Use (23/11/2026)

**Mục tiêu:** thay toàn bộ hiển thị Biển báo bằng **Nghi sử dụng điện thoại khi điều khiển phương tiện**; cải thiện nền tảng nhận diện mũ/nón và biển số mờ/nhiều xe, đồng thời thu thập dữ liệu theo giấy phép. **CHƯA** được xem là đã đạt mAP/Accuracy cao hơn V46; chưa có checkpoint 3 lớp mũ/nón, checkpoint phone-use hay bộ test thực tế trong ZIP.

## 1) Những thay đổi đã thực sự thực hiện

- **Giao diện:** bỏ công tắc Biển báo Việt Nam; bổ sung **Nghi dùng điện thoại khi lái xe** với trạng thái model. Module biển báo cũ được giữ trong code chỉ để tương thích file lịch sử, nhưng không còn được gọi từ quy trình phân tích thông thường. Không cài/tải model biển báo nữa.
- **Phone use:** module `app/phone_use.py`, chạy **chỉ khi người dùng bật** và model `models/phone_use.pt` có nhãn đặc thù đã được kiểm định. Gán vùng nhận diện vào người cùng xe máy/xe đạp bằng hình học bảo thủ; thông báo **Nghi sử dụng điện thoại – cần xác minh**. Nhãn `mobile`/`phone` riêng lẻ KHÔNG được kết luận sử dụng điện thoại khi lái xe. Không xác nhận vi phạm pháp luật.
- **Mũ:** giữ thuật toán phân biệt `helmet`, `sun_hat`, `no_helmet` khi có model ba lớp phù hợp; model nhị phân được hiển thị là `Nghi có mũ`, không kết luận chắc chắn.
- **Biển số:** giữ quét nhiều vùng, ghép biển 1:1 với xe, tracking và OCR qua nhiều frame của V46. Bổ sung lựa chọn xử lý **ảnh tĩnh tương phản thấp** bằng các biến thể CLAHE/gamma khi chế độ high accuracy bật; **không khôi phục ký tự bị mất hoàn toàn**. Không tạo chuỗi biển số giả.
- **Dữ liệu:** `tools/fetch_licensed_datasets.py` kết nối Roboflow Universe bằng API key cá nhân và chỉ tải nguồn có giấy phép đã được người dùng xác nhận; `tools/prepare_training_data.py` chuẩn hóa nhãn/loại ảnh trùng; `tools/augment_detection_train.py` tăng cường ảnh **train** có kiểm soát, không thay tập test.
- **Chạy thử:** có `test_v47_phone_use.py`, `test_v47_dataset_pipeline.py` và `tools/v47_readiness.py` kiểm tra trạng thái tệp không thực thi trọng số.

## 2) Cài trên máy đang chạy V46 — KHÔNG mất model, SQL, venv

Đóng ứng dụng. Giải nén V47 **vào một thư mục riêng**. Mở PowerShell trong thư mục V47 có `main.py`, chạy:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\NANG_CAP_V47_AN_TOAN.ps1 -TargetDir "C:\DUONG_DAN\THU_MUC_V46_DANG_CHAY"
```

Script tự sao lưu file nguồn, ghi đè **chỉ** module cần thiết, giữ `models/`, `.venv/`, `outputs/`, cấu hình SQL và toàn bộ database. Đối với `config.ini` cũ, script chỉ thêm các khóa cấu hình mới nếu thiếu và tắt công tắc biển báo. Nếu kiểm thử lỗi, source và config tự được phục hồi. Sau đó mở `RUN_APP.bat` trong thư mục cũ. Nếu cài V47 hoàn toàn riêng, chạy `BAT_DAU_V47.cmd` hoặc `pwsh -File .\CHECK_V47_AND_RUN.ps1`. Bản mới mặc định SQL là `localhost\SQLEXPRESS`; người dùng phải sửa cấu hình server theo máy mình.

```powershell
.\.venv\Scripts\python.exe -m tools.v47_readiness
```

**Không tự cài trọng số phone-use**: dự án chưa có model được train và kiểm chứng. Nếu không có checkpoint, để công tắc tắt; các chức năng YOLO, ANPR, helmet, SQL, video vẫn chạy.

## 3) Lấy và chuẩn bị dữ liệu (không scraping bừa bãi)

Nội dung dataset catalog được kiểm tra công khai ngày 23/11/2026:

| Task | Nguồn | Bộ dữ liệu/phiên bản | Giấy phép được hiển thị | Lưu ý |
| --- | --- | --- | --- | --- |
| Plate boxes | https://universe.roboflow.com/minhtam/vietnam-license-plate-hjswj-1rqzw/dataset/6 | minhtam/vietnam-license-plate-hjswj-1rqzw/6 | CC BY 4.0 | Không chắc có GT ký tự OCR |
| Helmet / cap | https://universe.roboflow.com/loz-me-dat/helmet-detection-traffic | loz-me-dat/helmet-detection-traffic/1 | CC BY 4.0 | Có rider/motobike cần bỏ khỏi nhãn 3 lớp |
| Phone use | https://universe.roboflow.com/vishnu-7vhoj/mobile-use-utkyr | vishnu-7vhoj/mobile-use-utkyr/2 | CC BY 4.0 | Có cả `mobile`, `rider using phone` — KHÔNG nhập nhầm |

Kiểm tra giấy phép gốc, điều khoản tải, nguồn ảnh, quyền riêng tư và ghi công trước khi dùng. Không thu thập hàng loạt ảnh biển số định danh của người dân nếu chưa được phép.

```powershell
.\.venv\Scripts\python.exe -m tools.fetch_licensed_datasets --catalog
.\.venv\Scripts\python.exe -m pip install roboflow
# Tạo ROBOFLOW_API_KEY từ tài khoản; KHÔNG gửi khóa lên ChatGPT / commit vào code
$env:ROBOFLOW_API_KEY = Read-Host "Paste your Roboflow API key"
.\.venv\Scripts\python.exe -m tools.fetch_licensed_datasets --source all --accept-license
```

Thư mục `datasets/source_downloads/<source>` lưu dataset và `PROVENANCE.json` có nguồn, giấy phép và thời điểm tải. Nếu hết quota, lỗi Internet hoặc cần đăng nhập, tool báo lỗi và không bịa kết quả. Dữ liệu **không đi kèm ZIP** do bản quyền và dung lượng.

Chuẩn hóa sau khi tải (nên làm từng bộ và rà nhãn bằng mắt):

```powershell
.\.venv\Scripts\python.exe -m tools.prepare_training_data --source datasets/source_downloads/headwear --task headwear --out datasets/prepared/headwear
.\.venv\Scripts\python.exe -m tools.prepare_training_data --source datasets/source_downloads/phone_rider --task phone --out datasets/prepared/phone
.\.venv\Scripts\python.exe -m tools.prepare_training_data --source datasets/source_downloads/plates_vn --task plate --out datasets/prepared/plate
```

Chỉ tăng cường ảnh TRAIN, giữ nguyên validation/test:

```powershell
.\.venv\Scripts\python.exe -m tools.augment_detection_train --dataset datasets/prepared/headwear --per-image 1
```

**Quan trọng:** dataset sát khung hình từ cùng video/camera có thể rò rỉ sang train/test dù hash khác nhau. Phải tự tách theo camera/clip/ngày để có đánh giá độc lập. Cần test riêng trên video và biển số từ giao thông Việt Nam.

## 4) Train model thật (miễn phí trên máy riêng nếu có GPU NVIDIA)

```powershell
.\.venv\Scripts\python.exe -m training.train audit --task phone --data datasets/prepared/phone/data.yaml
.\.venv\Scripts\python.exe -m training.train train --task phone --data datasets/prepared/phone/data.yaml --epochs 80 --imgsz 832 --batch 4 --device 0
# Sử dụng path thực tế tới best.pt đã sinh và tập test độc lập
.\.venv\Scripts\python.exe -m training.train val --task phone --data datasets/prepared/phone/data.yaml --weights training/runs/phone/weights/best.pt --imgsz 832 --device 0
# Chỉ sau khi kiểm tra tập test và sai số -> cài model vào ứng dụng
.\.venv\Scripts\python.exe -m tools.deploy_phone_model --weights training/runs/phone/weights/best.pt --data datasets/prepared/phone/data.yaml --install
```

Với mũ/nón, có sẵn `tools/train_headwear_v46.py`; đặt bộ dữ liệu đúng ba lớp và dùng `--audit-only` trước, chỉ `--install` khi có tập test và đạt kiểm định. Với biển số, train detector bằng `training.train --task plate`, không thay nhầm detector biển số bằng file checkpoint phone/mũ. Nhãn khung biển **không đủ** để đánh giá đúng toàn bộ ký tự OCR; cần GT chuỗi biển tách riêng, được thu thập hợp pháp.

## 5) Tiêu chí kiểm chứng bắt buộc

1. **Biển số:** Recall phát hiện trên ảnh nhiều xe (2–5+), tỷ lệ OCR exact-string trên biển nhìn thấy, màu biển, độ trễ; không đo trên ảnh biển bị khuất hoàn toàn rồi đòi khôi phục.
2. **Mũ/nón:** confusion matrix cho `helmet/sun_hat/no_helmet`, Precision/Recall từng lớp; đánh giá trên người đội cả nón vải, nón lưỡi trai, mũ full-face và người không đội.
3. **Điện thoại:** Precision/Recall đối với **người lái xe đang sử dụng điện thoại**, không tính phát hiện điện thoại trong túi hoặc hành khách là đúng.
4. **Video:** đo FPS, ID switch, độ trễ OCR theo Track ID; vạch đếm không được biến thành kết luận vi phạm khi chưa biết vạch thật, tín hiệu đèn.
5. **Gates:** phải so sánh cùng tập test V46 → V47 mới được tuyên bố có cải thiện. Các ngưỡng test mẫu là mục tiêu chứ không phải thành tích hiện tại.

## 6) Những gì CHƯA có trong release

- Trọng số `models/phone_use.pt` và `models/helmet.pt` ba lớp được huấn luyện thực tế; các model phát hiện biển số cũng không kèm ZIP.
- Dataset tải về và nhãn đã kiểm duyệt; chưa thể đo mAP/F1/Accuracy cải thiện.
- Kiểm thử trực tiếp trên Windows/GPU/NVIDIA webcam và SQL của người dùng.
- Kết luận sử dụng điện thoại hay vi phạm giao thông không thể tự động xác nhận bằng camera đơn.

Giữ lại nguyên bản V46 cũ đến khi kiểm thử V47 xong. Khi ổn định, mới cập nhật báo cáo/PPT và viết kịch bản demo.
