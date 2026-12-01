# Nguồn model AI – Final Demo (23/11/2026)

Đây là phần mềm học phần. Các file `.pt` **KHÔNG có sẵn trong ZIP** vì môi trường đóng gói không truy cập được máy chủ tải weights. Bản cài sẽ cố tải tại máy Windows **sau khi bạn khởi chạy `BAT_DAU_1_LAN.cmd` có Internet**, và tuyệt đối không ghi đè file model cũ.

| Tính năng | Nguồn chính | Checksum SHA-256 công bố | Giấy phép theo trang nguồn | Giới hạn |
|---|---|---|---|---|
| Xe/người COCO | `Ultralytics/YOLO11`, `yolo11s.pt` | Không ghim checksum (phiên bản `main` có thể thay đổi); bộ cài ghi hash lần tải | AGPL-3.0 | Nhận diện COCO, không chuyên biệt camera Việt Nam |
| Phát hiện vùng biển số VN | `neitpm/vn-plate-detection-benchmark`, `weights/yolov8n_edge.pt` | `873851543beeb9c6483c07e64b99400d1554a70244862b1cd70b62035b6431c2` | MIT theo model card | Chỉ **phát hiện vị trí**, không đọc ký tự; OCR qua EasyOCR. Kết quả công bố của tác giả không phải benchmark của bản này |
| Mũ bảo hiểm/không mũ | `iam-tsr/yolov8n-helmet-detection`, `best.pt` | `c8eb324e365cf4faeab491d9cc301535ec745171b55e8b1acadea62be5101a9d` | MIT theo model card | **2 lớp**, không phân biệt đáng tin cậy với nón vải/che nắng |
| Dùng điện thoại khi điều khiển xe | Chưa chọn model có kiểm chứng nguồn, nhãn và giấy phép phù hợp | Chưa có | Chưa có | **Tắt mặc định. Không khẳng định đã nhận diện được** |

Liên kết nguồn gốc:
- https://huggingface.co/Ultralytics/YOLO11
- https://huggingface.co/neitpm/vn-plate-detection-benchmark
- https://huggingface.co/iam-tsr/yolov8n-helmet-detection

**Cảnh báo bảo mật:** Trọng số `.pt` được lưu theo định dạng PyTorch và có thể thực thi mã Python khi nạp. Bộ cài chỉ tải từ các nguồn nêu trên, kiểm tra SHA-256 đối với biển số và mũ rồi mới lưu vào thư mục model. Quá trình tải và kiểm tra SHA **không** xác minh tính an toàn tuyệt đối của nội dung; việc nạp chỉ nên thực hiện nếu bạn tin cậy nguồn cung cấp. `MODEL_INSTALL_MANIFEST.json` lưu thời gian, checksum và nguồn.

**Cảnh báo giấy phép:** Model gốc và thư viện Ultralytics có điều kiện giấy phép AGPL-3.0; nếu công khai/chuyển giao phần mềm, cần kiểm tra nghĩa vụ tuân thủ. Không tự tuyên bố toàn bộ mô hình hoặc dữ liệu đều có giấy phép MIT. Không tự tải/cào ảnh thuộc bản quyền không cho phép.

**Giới hạn mũ ba lớp:** Có mô hình ba lớp khác trên mạng, nhưng bản này không tự tải vì chưa xác minh đầy đủ quyền và tính phù hợp với ảnh giao thông Việt Nam. Với model hai lớp, kết quả dương tính hiển thị **“Nghi có mũ”**, không khẳng định loại mũ hoặc vi phạm luật.

**Giới hạn ảnh biển bị mờ:** Phóng to, CLAHE, chỉnh phối cảnh và OCR nhiều biến thể chỉ hữu ích khi còn nét thật. Không thể khôi phục chắc chắn ký tự đã biến mất do nhòe/cháy sáng/che khuất. Khi không đọc được, phần mềm hiển thị “Chưa đọc rõ/Chưa đọc được ký tự”.

## Model dùng điện thoại – lựa chọn THỬ NGHIỆM, opt-in

Model: https://huggingface.co/jashwanthpeddisetty0712/violation-detection-yolov8
File: `best.pt` (lưu vào `models/phone_use.pt`), SHA256 trang nguồn: `04dd2796d8a507076fe1e208d996113ef37c08fc1586c40b509791523663aca8`. Có class `USING_MOBILE` được công bố.
**Không tìm được giấy phép rõ ràng trên trang model; chỉ khuyến nghị đánh giá học phần cục bộ khi người dùng đã chấp nhận. Không đưa file này vào ZIP và không tự ý phân phối lại.** Model cần kiểm chứng trên xe máy ở Việt Nam; chưa biết tỷ lệ đúng.
Lệnh cài yêu cầu đồng thời `-InstallPhoneDemo -AcceptPhoneUnknownLicense`. Trọng số `.pt` có rủi ro bảo mật khi thực thi PyTorch, chỉ chấp nhận nếu tin cậy tác giả.

**Quy tắc hiển thị mũ theo yêu cầu demo**: Mọi dự đoán nhãn `helmet` hoặc `sun_hat` đều hiển thị `Có mũ` và độ tin cậy trên màn hình; trường `type` gốc vẫn giữ trong luồng dữ liệu. Điều này KHÔNG khẳng định đó là mũ bảo hiểm đạt chuẩn hoặc chứng minh đã cải thiện độ chính xác.
