# Hướng dẫn sửa nhãn mũ và cài model điện thoại (V47)

## Mũ/nón theo yêu cầu demo
- Model trả về `helmet` **hoặc** `sun_hat` thì trên ảnh/video hiển thị **Có mũ 72%** (72% chỉ là ví dụ confidence của model).
- Không phân biệt nón vải với mũ bảo hiểm nếu chỉ có `helmet/no_helmet`; **Có mũ không có nghĩa là mũ đạt tiêu chuẩn bảo hiểm**.
- Model hai lớp không có căn cứ xác nhận người đầu trần => nhãn không xác định vẫn được giữ để tránh kết luận sai.
- Nhãn sử dụng trong mọi chế độ có nhận diện mũ, không chỉ Trang chủ.

## Cài điện thoại thử nghiệm bằng một lệnh
Mở PowerShell trong thư mục chứa `main.py` rồi chạy:

```powershell
& .\TU_DONG_KIEM_TRA_VA_CHAY.ps1 -TryRecoverModels -InstallVerifiedModels -InstallPhoneDemo -AcceptPhoneUnknownLicense -ReadOnlySqlProbe
```

- Chỉ chạy lệnh có `-AcceptPhoneUnknownLicense` khi bạn **đã đọc giới hạn giấy phép** bên dưới và chấp nhận sử dụng cho việc đánh giá học phần cục bộ. Không tự động phân phối lại model này.
- Dự án trên Hugging Face `jashwanthpeddisetty0712/violation-detection-yolov8` công bố checkpoint `best.pt` với lớp `USING_MOBILE` và SHA256 `04dd2796d8a507076fe1e208d996113ef37c08fc1586c40b509791523663aca8`. Giấy phép model **không được nhà xuất bản công bố** tại thời điểm kiểm tra. Vì vậy chương trình không tự tải nếu bạn chưa cho phép riêng.
- Chỉ có thể hiển thị **Nghi dùng điện thoại • cần xác minh** khi model có nhãn dùng điện thoại và gán được phát hiện vào người cùng phương tiện. Nhãn `phone` thông thường không đủ kết luận.
- Model bên thứ ba có thể mắc lỗi trên giao thông Việt Nam và checkpoint `.pt` có nguy cơ thực thi mã khi nạp; SHA256 kiểm tra tính toàn vẹn file, KHÔNG chứng minh độ tin cậy/an toàn nội dung. Không dùng làm căn cứ xử phạt.
- Nếu không thể tải model hoặc không tương thích, tắt công tắc Điện thoại; việc nhận diện mũ, xe, biển số, SQL vẫn thực hiện độc lập.

## Cách chạy khi đã cài xong (không cài lại)

```powershell
& .\TU_DONG_KIEM_TRA_VA_CHAY.ps1 -ReadOnlySqlProbe
```

Lưu ý: chỉ kiểm tra được mã nguồn/logic ở môi trường đóng gói; chưa xác nhận accuracy, GPU hoặc SQL trên Windows của người dùng.
