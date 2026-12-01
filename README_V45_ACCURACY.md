# YOLO Traffic Manager — V45 Accuracy Foundation (22 Nov 2026)

## Thực hiện dựa trên V44

**Các thay đổi có mã nguồn và kiểm thử hồi quy:**

- Ảnh tĩnh độ phân giải cao: sau một lần quét full-frame bằng model biển số, nếu số box biển tìm thấy ít hơn số xe, có thể quét thêm tối đa 4 tile chồng lấn, ghép tọa độ về ảnh gốc và khử box lặp. Chỉ dùng **box thật** do model detector trả về, không tự suy ra ký tự biển số. Có thể tắt bằng `anpr_multi_tile_enabled = no`.
- Số nhiều biển được ghép một-một bằng hàm `match_plates_to_vehicles` kế thừa V44; trường hợp trùng/không rõ người sở hữu được bỏ qua. OCR & màu biển vẫn dùng thuật toán V44, chưa fine-tune model.
- Kiểm tra bộ nhãn của model đội đầu với `headwear_class_capabilities`: phải có **helmet, no_helmet, sun_hat** mới có thể nhận dạng 3 nhãn ở mức hỗ trợ kỹ thuật. Nếu chỉ có hai nhãn, hệ thống không thể chứng minh phân biệt nón che nắng. Việc có 3 nhãn vẫn KHÔNG chứng minh chính xác.
- Thêm `python -m tools.v45_readiness [--inspect-weights]` để đánh giá sẵn sàng model local. `--inspect-weights` chỉ dùng với file `.pt` **tin cậy**, vì tải checkpoint PyTorch có rủi ro pickle.
- Bộ `test_v45_accuracy_foundation.py` thử nghiệm nhãn đầu, xử lý quét tile, khử việc nhận khi bị tắt.

## Không có trong ZIP

- Không kèm `.pt` (nón / biển số) hoặc dữ liệu có nhãn. Không tự huấn luyện và không tạo độ chính xác AI giả.
- Chưa kiểm chứng GPU trên Windows, video/camera, SQL Server hoặc mức tăng Precision, Recall, F1, mAP, OCR exact-match trên dữ liệu thật.
- Quét tile có thể khiến ảnh lớn chạy chậm hơn; video/camera vẫn sử dụng hạn mức realtime V44.

## Cài bản nâng cấp

1. Sao lưu thư mục V44 và SQL Server hiện có.
2. Dùng ZIP patch `YOLO_V45_ACCURACY_PATCH.zip`, giải nén, chạy `INSTALL_V45_PATCH.ps1 -ProjectPath '...thu muc V44...'` từ PowerShell. Script chỉ thay `app/anpr.py`, `app/config.py`, `app/violation_engine.py` và thêm công cụ/test mới; sao lưu bản cũ và giữ `models/`, `.venv`, `config.ini` SQL, cơ sở dữ liệu.
3. Chạy trong thư mục dự án V44:

   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -p 'test_v*.py' -q
   .\.venv\Scripts\python.exe -m tools.v45_readiness
   # Chỉ với model mũ của nguồn tin cậy:
   .\.venv\Scripts\python.exe -m tools.v45_readiness --inspect-weights
   .\RUN_APP.bat
   ```

## Trước khi khẳng định độ chính xác tăng

- Chụp video/ảnh có biển số **thật sự nhìn thấy**. Xe máy đi chính diện thường không lộ biển sau.
- Tập test độc lập có các ảnh nhiều xe/biển: góc nghiêng, biển 2 dòng, biển trắng/vàng/xanh/đỏ, vật cản, ngày/đêm.
- Tập test độc lập để phân biệt mũ: `helmet`, `no_helmet`, `sun_hat` và `unknown` (không suy diễn khi mờ/che). Nên chia theo nguồn camera để tránh leakage.
- `training/train.py` đã có sẵn `audit/train/val --task headwear`; dùng `docs/V43_HEADWEAR_DATA_YAML_EXAMPLE.yaml` làm mẫu sửa đường dẫn. Fine-tune trên ảnh được phép sử dụng, kiểm tra chất lượng nhãn và đo confusion matrix.
- `tools/evaluate_v43_accuracy.py` hỗ trợ tổng hợp đánh giá từ CSV nhãn-thật/dự đoán, không nên coi Confidence là Accuracy.

## Lệnh tham khảo huấn luyện (chỉ khi có dataset thật)

```powershell
.\.venv\Scripts\python.exe training\train.py audit --task headwear --data datasets\headwear\data.yaml
.\.venv\Scripts\python.exe training\train.py train --task headwear --data datasets\headwear\data.yaml --weights yolo11s.pt --imgsz 832 --epochs 80 --batch 4 --device 0
.\.venv\Scripts\python.exe training\train.py val --task headwear --data datasets\headwear\data.yaml --weights training\runs\headwear\weights\best.pt --device 0
```

Kiểm tra vị trí weights thực tế trong kết quả training, không giả định thư mục luôn giống ví dụ. Chỉ chuyển model mới vào `models/helmet.pt` sau khi test model mới tốt hơn baseline trên cùng tập test.
