# Huấn luyện YOLO cho YOLO Traffic Manager V17

**Hiện trạng:** Chưa có dataset gán nhãn trong ZIP và chưa chạy training. Đây là công cụ huấn luyện/đánh giá thật, không chứa kết quả giả.

## Chuẩn bị dữ liệu

Tạo `datasets/vehicle/` và `datasets/plate/` với ảnh và nhãn YOLO detection tương ứng. Ví dụ:

```text
datasets/vehicle/
  dataset.yaml
  images/train/  images/val/  images/test/
  labels/train/  labels/val/  labels/test/
```

Trong `dataset.yaml` ghi:

```yaml
path: datasets/vehicle
train: images/train
val: images/val
test: images/test
names:
  0: car
  1: motorcycle
  2: bus
  3: truck
```

**Lưu ý path:** `path` tương đối được giải từ vị trí tệp YAML. Đặt `path: .` nếu `dataset.yaml` nằm ngay trong `datasets/vehicle/`, hoặc dùng đường dẫn tuyệt đối. Tránh trộn frame gần nhau của cùng video giữa train/val/test; bộ kiểm tra tự động chỉ nhận ra ảnh trùng byte. Gán nhãn toàn bộ phương tiện nhìn thấy; ảnh không có vật thể là negative hợp lệ. Tập `plate` dùng `names: {0: license_plate}` và bounding box bao quanh toàn biển (không phải từng ký tự).

## Windows PowerShell (tại thư mục gốc của dự án)

```powershell
python -m pip install -r requirements.txt
python -m pip install pyyaml
python training/train.py audit --task vehicle --data datasets/vehicle/dataset.yaml
python training/train.py train --task vehicle --data datasets/vehicle/dataset.yaml --weights yolo11s.pt --epochs 100 --imgsz 960 --batch 8 --device 0
python training/train.py val --task vehicle --data datasets/vehicle/dataset.yaml --weights training/runs/vehicle/weights/best.pt --imgsz 960 --device 0
python training/deploy.py --task vehicle --weights training/runs/vehicle/weights/best.pt --confirmed-evaluated
```

Đổi `--device 0` thành `--device cpu` nếu không có GPU NVIDIA. Kiểm tra tên thư mục trong `training/runs/` khi có nhiều lần train (Ultralytics có thể tạo `vehicle2`, ...).

Huấn luyện model định vị biển số **riêng**:

```powershell
python training/train.py audit --task plate --data datasets/plate/dataset.yaml
python training/train.py train --task plate --data datasets/plate/dataset.yaml --weights yolo11n.pt --epochs 100 --imgsz 960 --batch 8 --device 0
python training/train.py val --task plate --data datasets/plate/dataset.yaml --weights training/runs/plate/weights/best.pt --device 0
python training/deploy.py --task plate --weights training/runs/plate/weights/best.pt --confirmed-evaluated
```

## Điều kiện trước khi đưa vào phần mềm

1. Tách tập **test độc lập theo camera/ngày/video**, không train trên test.
2. Mở ảnh đối chiếu nhãn, kiểm tra lớp sai và biển hai dòng, ảnh đêm, nhòe, che khuất.
3. So sánh **precision, recall, mAP50, mAP50-95 từng lớp** với baseline trên cùng tập test. Không kết luận từ mAP train.
4. Đối với biển số, detector tốt chưa đủ: đo thêm **tỷ lệ đọc đúng toàn chuỗi** của OCR trên cùng ảnh xe.
5. Chỉ chạy `deploy.py` khi mô hình mới tốt hơn hoặc đạt ngưỡng vận hành đặt ra. Giữ file backup.
6. Không có cách bảo đảm đúng 100% với ảnh mờ nặng, che khuất hoặc biển không đọc được. Kết quả độ tin cậy thấp nên chuyển sang xác minh thủ công.

**Tương thích:** Detector xe yêu cầu lớp đúng tên `car`, `motorcycle`, `bus`, `truck`. Tập dữ liệu tùy chỉnh sử dụng các tên khác sẽ không hoạt động đúng trong ứng dụng. Nếu train plate detector, `config.ini` hiện ưu tiên `models/vn_license_plate.pt`.
