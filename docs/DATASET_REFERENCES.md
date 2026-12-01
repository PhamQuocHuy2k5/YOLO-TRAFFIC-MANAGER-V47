# Dataset & model references cho V14

Các nguồn này dùng để tham khảo, benchmark hoặc fine-tune. Ứng dụng hỗ trợ benchmark và model biển số Việt Nam tùy chọn.

## Biển số Việt Nam

- Roboflow — Vietnam License Plate:
  https://universe.roboflow.com/minhtam/vietnam-license-plate-hjswj-1rqzw/dataset/6
- Roboflow — Vietnam License Plate (car / motorcycle / plate):
  https://universe.roboflow.com/datnguyentan/vietnam-license-plate-w6gdc
- GitHub — Vietnamese license plate dataset / ANPR resources:
  https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md
- GitHub — Vietnamese ANPR pipeline tham khảo (YOLO11 + ByteTrack + OCR voting/regex):
  https://github.com/ddkhoa2605/LicensePlateDetection

## Pretrained detector biển số

- YOLO11 License Plate Detection (MorseTechLab):
  https://github.com/morsetechlab/Yolov11-License-Plate-Detection
  https://huggingface.co/morsetechlab/yolov11-license-plate-detection

## Phương tiện giao thông

- Kaggle — Multi Vehicle Detection Challenge:
  https://www.kaggle.com/competitions/3-lc-multi-vehicle-detection-challenge/data

## Nguyên tắc benchmark

1. Không trộn ảnh test vào train/validation.
2. Đánh giá riêng: phát hiện xe, phát hiện biển, OCR toàn chuỗi, màu biển.
3. Chỉ thay `models/vn_license_plate.pt` khi model mới tốt hơn trên test set độc lập.
4. Luôn benchmark trên dữ liệu thật của đề tài: ngày/đêm, góc xiên, motion blur, xe máy, ô tô, camera cao.
5. Với OCR, theo dõi exact-match toàn biển số, không chỉ độ đúng từng ký tự.
6. Ghi rõ nguồn dataset và giấy phép sử dụng trong báo cáo nếu fine-tune.
