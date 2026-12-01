# YOLO Traffic Manager HP V44 — GÓI TỔNG HỢP (21/11/2026)

**Cài một lần:** Giải nén vào thư mục RIÊNG, không đè V42/V43; mở PowerShell tại đây → `& .\SETUP_V44_AND_RUN.ps1`. Cần Python 3.11 và Internet lần đầu; model ONNX được tải theo lựa chọn, cache tải lại tránh lặp. SQL Server cũ không bị xóa; muốn dùng SQL đã có, cấu hình lại `[sqlserver]` trong `config.ini`. Sao lưu SQL trước khi chuyển môi trường.

## Những gì THỰC SỰ CÓ TRONG MÃ NGUỒN
- Giữ V43: ANPR đa biển số ảnh tĩnh, màu nền, nhận diện mũ bảo hiểm với nhãn `sun_hat` **chỉ khi model hỗ trợ**.
- Đếm qua VẠCH ĐẾM ĐỘC LẬP: đặt 2 đầu vạch bằng `counting_line_x1/y1/x2/y2` trong `config.ini` (0..1). Có vùng trễ (hysteresis), 2 quan sát ổn định trên mỗi phía, tối thiểu dịch chuyển, chống đếm trùng theo ID, chỉ đếm phương tiện, không cộng người. Cần camera tương đối cố định và đúng tọa độ vạch. Vạch đếm không đồng nghĩa vạch dừng pháp lý.
- Làn/vạch đường OpenCV: thêm kiểm tra hình học 2 biên phối cảnh, không còn gắn nhãn **LANE 100%** với cạnh không có kiểm chứng. Vạch dừng/đường ngang cảnh báo chỉ khi có nhiều cạnh ngang tương ứng; ưu tiên không kết luận khi thiếu chứng cứ.
- Biển báo VN: có công tắc GUI, chỉ bật khi có model YOLO chuyên dụng. Script tải model mở `liamxdev/vtsr` ONNX INT8 và mapping tiếng Việt (license AGPL-3.0). **56 lớp**, KHÔNG phải toàn bộ QCVN 41:2024. Bỏ qua/không dự đoán các biển ngoài class model. Kết quả ảnh/video vẽ khung; mã lớp trên ảnh, tên tiếng Việt ở metadata/khung realtime.
- Giữ nguyên luồng SQL, báo cáo và giao diện V43.

## CÁCH CẤU HÌNH VẠCH ĐẾM
Ví dụ ảnh 1920×1080: `counting_line_x1=.15, y1=.68`, `counting_line_x2=.85, y2=.66` → vạch hơi nghiêng từ (288,734) tới (1632,713). Vạch đếm nên nằm tại vùng đường đi qua, hai đầu không kéo ra ngoài ROI. Tracking phải ổn định, không nên đếm trong một khung ảnh tĩnh.

## ĐIỀU KIỆN ĐỂ NHẬN DIỆN *TẤT CẢ* BIỂN BÁO VIỆT NAM
Phải xây dựng bảng taxonomy QCVN 41:2024/BGTVT, thu thập và gán nhãn ảnh **tất cả lớp cần thiết**, có cả biển phụ, biển có chữ/nhiều biến thể; train/fine-tune model và đánh giá trên test có nhãn. Dataset 56 lớp **không chứng minh** bao phủ toàn bộ danh mục. Các biển hiếm/biển có nội dung chữ có thể cần hai bước detector+OCR. Các quy định về biển báo tham khảo Thông tư 51/2024/TT-BGTVT, hiệu lực 01-01-2025; đối chiếu văn bản chính thức trước nghiệm thu.

## CÁC BƯỚC NGHIỆM THU BẮT BUỘC
1. So sánh V43/V44 trên **cùng 10 video** đường khô/ướt, vạch nghiêng, xe che khuất, cùng góc camera; kiểm tra false stop-line, missing lane.
2. Đếm thủ công từng ID vượt vạch (xe đi 2 chiều/đổi hướng, hai xe gần nhau), đối chiếu bộ đếm. Đo MAE, MAPE (khi ground truth >0), precision/recall crossing theo sự kiện.
3. Ảnh có 2–5 biển số, kiểm tra chữ OCR, màu biển, ghép đúng xe; không ép OCR khi mờ.
4. Ảnh có mũ bảo hiểm/nón che nắng/đầu trần và không xác định, kiểm thử confusion matrix khi có model 3 nhãn.
5. Traffic signs: tính per-class mAP, recall; các lớp KHÔNG có trong 56 lớp phải được báo là chưa hỗ trợ. Kết quả không dùng làm quyết định phạt giao thông.
6. Chạy test hồi quy, thử SQL/excel/PDF, đo FPS NVIDIA so với trước. **Unit test không phải mAP/accuracy.**

## QUẢN LÝ AN TOÀN
Không tự động ghi đè model V42; ONNX tải từ repo do bên thứ ba vận hành, xem nguồn và điều khoản trước khi chấp nhận; ONNX an toàn hơn pickle nhưng vẫn nên dùng model từ nguồn đáng tin. Không có model đính kèm trong ZIP vì không thể tải trực tiếp vào môi trường tạo gói. Người dùng chỉ cần tải ZIP MỘT LẦN, script tự cài thành phần thiếu sau đó.

Tham khảo: https://vanban.chinhphu.vn/?docid=211908&pageid=27160 ; https://huggingface.co/liamxdev/vtsr

## TẬP DỮ LIỆU BIỂN BÁO ĐỦ DANH MỤC (ĐƯỜNG DÀI HẠN)

Khi đã có tập YOLO `datasets/vn_signs_all.yaml` gán nhãn theo mã QCVN, chạy:

```powershell
.\.venv\Scripts\python.exe training\train.py audit --task sign --data datasets\vn_signs_all.yaml
.\.venv\Scripts\python.exe training\train.py train --task sign --data datasets\vn_signs_all.yaml --weights yolo11s.pt --epochs 100 --imgsz 960 --batch 4 --device 0
.\.venv\Scripts\python.exe training\train.py val --task sign --data datasets\vn_signs_all.yaml --weights DUONG_DAN_BEST_PT --device 0
```

Không dùng bộ ảnh/các nhãn giả để đạt đủ danh mục. Cần thẩm tra nguồn hình, quyền sử dụng và kiểm thử ngoài phân phối.
