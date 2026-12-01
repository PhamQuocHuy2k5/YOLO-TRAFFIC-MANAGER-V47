# YOLO Traffic Manager HP — đánh giá định lượng AI (V39 Benchmark)

Bổ sung độc lập từ gói V38. Không thay đổi GUI, nhận diện, OCR, SQL hay cấu hình mặc định. Không có trọng số hoặc dataset thật trong ZIP. Không có kết quả AI đo sẵn.

## 1. Nguồn dữ liệu và điều kiện sử dụng

- UIT-VinaDeveS22 (UIT Together): https://uit-together.github.io/datasets/ — nguồn camera Việt Nam, nhiều điều kiện ánh sáng/thời tiết. Liên kết GitHub do nhóm công bố trả 404 tại lần kiểm tra 20/11/2026. Không giả định đã tải dữ liệu.
- Phương án thay thế: VDTSE của nhóm HCMUT, https://github.com/TuanTNG/VDTSE#3-dataset-preparation . README mô tả 1029 ảnh được gán nhãn thủ công tại TP.HCM, 5 lớp, định dạng COCO và liên kết Google Drive. Xác minh quyền truy cập / quyền sử dụng với tác giả trước khi tải; chưa tải hoặc kiểm tra chất lượng từng nhãn. Chỉ dùng tập validation/test có provenance rõ. Nếu không có split độc lập, phải chia theo video/camera trước khi thử cấu hình (không chia ngẫu nhiên các frame gần nhau).
- Mũ bảo hiểm: https://huggingface.co/datasets/H1eu10/TrafficHelmet-DS — thẻ dataset ghi binary classification, CC BY 4.0; chưa đủ căn cứ để dùng trực tiếp cho mAP bounding box. Cần bộ nhãn vùng đầu hoặc người đội/không đội mũ có định nghĩa phù hợp model `helmet.pt`. Không dùng nhãn ảnh làm bbox.
- Ultralytics: https://docs.ultralytics.com/modes/val ; https://docs.ultralytics.com/guides/yolo-performance-metrics .

## 2. Chạy trên Windows

1. Giải nén, đặt dataset thật vào thư mục riêng. Xác định file COCO JSON của split và thư mục ảnh sao cho `file_name` trong JSON trỏ đến ảnh thật. JSON có `images`, `annotations`, `categories`, `bbox` [x,y,w,h] pixel.
2. Nếu cài mới: chạy `.\SETUP_WINDOWS.bat`. Nếu đã có V38 đang chạy, có thể chỉ chép thư mục `benchmark`, `RUN_BENCHMARK.bat` và tài liệu này vào V38 gốc, giữ nguyên `.venv` và weights đã có.
3. Chạy `.\RUN_BENCHMARK.bat`. Nhập đường dẫn, tên dataset, split `val`, lớp có nhãn, model và kích thước. Danh sách lớp được in từ JSON. Chỉ chọn lớp được gán nhãn đầy đủ. Nếu tên khác, tạo JSON ánh xạ, ví dụ `{"motorbike":"motorcycle"}`. Không tự gộp van thành car hoặc fire truck thành truck khi chưa định nghĩa taxonomy và thẩm định nhãn. Nếu các lớp ngoài phạm vi có thể bị nhầm vào lớp đánh giá, nêu hạn chế. `person` chỉ đo nếu dataset gán nhãn person đầy đủ.
4. Thử YOLO11n và YOLO11s, 640 và 768 (GPU 4GB có thể không đủ VRAM ở một số cấu hình; nếu lỗi, báo lỗi và giảm kích thước cho tất cả ứng viên cần so sánh, không tự đổi trên test). Cấu hình V38 mặc định CPU YOLO11s/768; trên RTX 3050 4GB GUI chọn YOLO11n/640 nếu CUDA khả dụng. Đây là benchmark detector FP32 độc lập, không tái hiện nguyên pipeline app (tile, TTA, ROI, NMS riêng, tracking, OCR, FP16).
5. Chọn cấu hình trên validation dựa trên mAP50:95, recall và tốc độ. Chốt trước khi mở test; chạy test với đúng 1 checkpoint, 1 size, ngưỡng đã chốt. Có thể đánh giá baseline đã định trước trên test một lần riêng, không chọn cấu hình lại từ test. Chỉ kết luận cải thiện khi có số liệu.
6. Kết quả lưu `outputs/benchmark/<timestamp>/`: metrics.json, predictions.json, per_class.csv, benchmark.xlsx (biểu đồ), doan_bo_sung_bao_cao.md. Thời gian chạy phụ thuộc dữ liệu/GPU; tải weights chính thức lần đầu cần mạng. Không dùng output phần dở dang làm kết quả.

CLI ví dụ (thay đường dẫn/lớp theo dữ liệu thật):

```powershell
& .\.venv\Scripts\python.exe -m benchmark.run --annotations 'D:\dataset\val.json' --images 'D:\dataset\images' --dataset VDTSE --split val --classes bicycle,motorcycle,car,bus,truck --models yolo11n.pt yolo11s.pt --sizes 640 768 --device auto
```

Thêm `--check-only` để kiểm tra dữ liệu mà chưa chạy AI. Công cụ kiểm tra ID, đường dẫn, dimensions, bbox và số mẫu từng lớp; giữ ảnh âm (không có đối tượng thuộc lớp chọn). Công cụ từ chối nhãn crowd/ignore của lớp chọn thay vì xử lý sai. Để hỗ trợ crowd/ignore hoặc xác nhận tương thích COCO chính thức, cần chạy COCOeval độc lập và đối chiếu kết quả.

## 3. Phương pháp và giới hạn

- Match dự đoán với nhãn thật cùng lớp theo confidence giảm dần, IoU >= ngưỡng; mỗi nhãn chỉ match 1 lần. TP/FP/FN, Precision, Recall, F1 micro và từng lớp tại IoU .50, confidence .38 mặc định. P=0 nếu không có dự đoán; Recall có mẫu thật, không chia 0.
- AP theo 101 điểm recall (COCO-style), IoU .50:.05:.95; tối đa 100 dự đoán mỗi ảnh/lớp; model.conf floor .001 và max_det 450 toàn ảnh. mAP là trung bình các lớp được chọn có GT; không phải COCOeval chính thức, không có crowd/ignore, chưa đối chiếu implementation chính thức. Không gọi mAP là accuracy. FPS inference không phải FPS app (wall_fps riêng gồm đọc ảnh/predict). Hash tập ảnh, annotation và checkpoint (nếu local), version thư viện, thiết bị được ghi vào JSON.
- Không đánh giá biển số, màu biển, mũ, tracking, vạch đường hay SQL bằng mAP xe. Đếm video dùng `tools/evaluate_video_counts.py`, CSV số đếm thủ công từng lớp; chạy video cùng cấu hình, không đếm số box trên tất cả frame. Với OCR: exact-match trên biển đọc rõ, tách coverage và tỷ lệ đọc đúng. Mũ cần bbox và 2 lớp tương thích; không có model thì ghi chưa nghiệm thu.

## 4. Bổ sung báo cáo 4 chương

Thêm vào chương kiểm thử/đánh giá: mục tiêu, nguồn & quyền dữ liệu, split và số ảnh/đối tượng từng lớp, cấu hình baseline/candidate, phương pháp P/R/F1/mAP, bảng tổng hợp/per-class, phân tích lỗi & tốc độ. Sao chép đoạn kết quả đo từ `doan_bo_sung_bao_cao.md` sau khi chạy và kiểm tra. Giữ nguyên 50 PASS / 0 FAIL nếu đó là kết quả kiểm thử của báo cáo gốc; không thay bằng số test mới trừ khi mô tả chính xác phiên bản/phạm vi. Không điền phần trăm trước khi đo.

Tình trạng bàn giao: 112 bài kiểm thử unittest đạt trong môi trường hiện tại (105 cũ + 7 mới); môi trường thiếu Ultralytics, pyodbc, CUDA, dữ liệu thật và weights. Dòng kiểm tra phụ thuộc trong test_system vẫn FAIL đối với một số thư viện, không phải nghiệm thu hệ thống. Chưa chạy benchmark thực tế, chưa đo cải thiện AI, chưa xác nhận Excel từ inference thật. Không sửa cấu hình sản phẩm cho đến khi có kết quả.
