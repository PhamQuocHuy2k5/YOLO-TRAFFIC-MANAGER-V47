# YOLO Traffic – Bản thử nghiệm Nhóm 2 (nâng cấp nhận diện người / PDF / biển báo)

## Thay đổi có thật trong mã nguồn
- `config.ini`: `vehicle_only = no`, kích hoạt lớp **person** vốn đã có trong COCO và hệ thống thống kê; giảm ngưỡng riêng `class_conf_person` từ 0.60 về 0.38. Không tự tuyên bố tăng độ chính xác; thay đổi này có thể tăng Recall và cũng có thể tăng false positive. Bạn có thể đổi lại `yes` hoặc tăng ngưỡng nếu nhiều nhận diện nhầm.
- `app/reporting.py`: PDF PRO thêm khung tóm tắt điều hành, xếp hạng đối tượng và lưu ý confidence khác accuracy; các biểu đồ, bảng và thư mục `outputs` giữ nguyên.
- `detect_traffic_signs.py`: **công cụ thử nghiệm riêng**, nhận diện `stop sign` và `traffic light` bằng YOLO COCO. Với weights biển báo chuyên dụng, công cụ có thể nhận diện những class có trong weights đó; KHÔNG tự động hỗ trợ đầy đủ biển báo Việt Nam. Không sửa mô hình hay luồng nhận diện trong GUI.

## Chạy
1. Giải nén dự án ở thư mục mới, giữ `config.ini` của bản mới (sao lưu cấu hình SQL cũ nếu cần).
2. Máy mới chạy `SETUP_WINDOWS.bat` và cấu hình SQL Server theo hướng dẫn có sẵn; máy đã cài chạy `RUN_APP.bat`.
3. Thử 10–30 ảnh có người và phương tiện, ghi các trường hợp bỏ sót/nhầm so với bản trước.
4. Để thử biển báo: `python detect_traffic_signs.py --source "C:\\path\\to\\image.jpg"`; đầu ra tại `outputs/traffic_signs/`.
5. Không dùng `yolo11s.pt` để tuyên bố nhận diện biển cấm rẽ, cấm đỗ, tốc độ v.v.; cần model chuyên dụng được kiểm chứng với biển báo Việt Nam.

## Cách đánh giá trung thực
- Lập tập 50–200 ảnh/video frame có gán nhãn người, ô tô, xe máy..., cố định tập ảnh trước/sau.
- Đếm TP, FP, FN theo IoU ≥ 0.5 và từng lớp; tính Precision/Recall/F1, không dùng confidence thay độ chính xác.
- Với biển báo chuyên dụng: chọn model từ nguồn rõ ràng, kiểm tra danh sách class, đánh giá trên biển báo Việt Nam thực tế.

## Giới hạn kiểm thử
- Đã kiểm tra cú pháp Python, cấu hình và chạy thử nhánh sinh PDF bằng dữ liệu tổng hợp khi môi trường hỗ trợ.
- Chưa kiểm thử GPU NVIDIA, SQL Server, cuộn GUI và camera trên máy Windows của người dùng.
