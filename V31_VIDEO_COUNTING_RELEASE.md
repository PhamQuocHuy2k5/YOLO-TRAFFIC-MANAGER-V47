# YOLO Traffic V31 — báo cáo video phân loại và đối soát

Phiên bản nguồn: V30.1 CPU ANPR.

## Thay đổi đã triển khai

- **Tổng kết video:** số người và từng loại phương tiện trong báo cáo tổng kết được lấy từ các track đạt điều kiện ổn định (theo ID, không tự khẳng định là số cá thể duy nhất). Trước đó, khi bật vạch đếm và có sự kiện, tổng kết có thể thay bằng lượt qua vạch, gây hiểu nhầm và bỏ sót đối tượng không vượt vạch.
- **Lượt qua vạch riêng:** vẫn ghi trong `traffic_events` tại SQL Server và thống kê riêng trong file phiên. Không dùng lượt qua vạch thay cho tổng số track.
- **Ba file báo cáo theo video:** tại `outputs/` cùng tên video kết quả, hậu tố `_thong_ke.xlsx`, `_thong_ke.csv`, `_thong_ke.json`. Excel gồm các sheet Tổng quan, Theo dõi, Qua vạch; có biểu đồ phân loại đối tượng khi có dữ liệu. JSON có phương pháp đếm và giới hạn. CSV có dấu BOM UTF-8 để Excel đọc tiếng Việt.
- **Giao diện:** thông báo số lượng theo loại và đường dẫn file xuất ngay ở Kết quả nhận diện; confidence được ghi nhãn là *tin cậy TB*, không phải tỷ lệ cơ cấu.
- **Khung vẽ:** giữ cả người và xe máy khi chúng chồng lên nhau; không triệt tiêu khung người chỉ vì box phủ lên box xe máy.
- **Không thay đổi cấu trúc database**; các dòng tổng kết theo lớp vẫn được lưu trong `detection_details`, sự kiện qua vạch trong `traffic_events` như trước.

## Trình tự thử nghiệm trên Windows

1. Giải nén bản V31 sang thư mục mới, không ghi đè bản đang dùng.
2. Cài `SETUP_WINDOWS.bat` nếu thư mục mới chưa có `.venv`; file `RUN_APP.bat` dùng Python của `.venv`.
3. Chọn 1 video giao thông ngắn 15–30 giây; để tắt OCR và biển báo trong lần đầu đo nhận diện xe/người.
4. Chạy nhận diện đến hết, kiểm tra trang Kết quả nhận diện và `outputs/*_thong_ke.xlsx`.
5. Mở Excel: sheet `Tổng quan` phải có số người, ô tô, xe máy, xe buýt, xe tải, xe đạp nếu phát hiện; sheet `Qua vạch` chỉ có sự kiện thực ghi nhận được. Kiểm tra cả `CSV` và `JSON`.
6. Bật đếm qua vạch và chạy lại cùng video; tổng số track và lượt qua vạch phải được trình bày riêng.
7. Bật OCR khi cần và so sánh độ trễ; PyTorch CUDA vẫn cần cài đúng trên máy Windows nếu đang `+cpu`.

## Giới hạn chưa nghiệm thu

- **Chưa đo được độ chính xác video thực tế** vì chưa có video gán nhãn, GPU Windows và model đầy đủ trong môi trường kiểm thử hiện tại.
- Số track có thể cao hơn số xe/người thật nếu BoT-SORT đổi ID, hoặc thấp hơn nếu tracker mất ID; không thay thế bằng “độ chính xác 99%”.
- Việc giữ hai khung người/xe máy chỉ sửa hiển thị khi box chồng; không chứng minh mAP tăng.
- Nếu video dừng sớm, báo cáo đánh dấu `stopped`, dữ liệu chỉ phản ánh đoạn đã xử lý.
- Model biển báo Việt Nam vẫn phải được cung cấp và kiểm thử riêng; không có trong ZIP này.
- Khi không có track đủ ổn định, báo cáo dùng **ước lượng số đối tượng đồng thời lớn nhất**, có ghi rõ phương pháp.

## Kiểm thử trong môi trường tạo bản

`python -m unittest discover -p 'test*.py' -q` — 62 bài `unittest` đạt trong môi trường Linux. Kiểm tra cú pháp bằng `compileall`. Các thư viện CustomTkinter/Ultralytics/EasyOCR/pyodbc và GPU/SQL Server không có sẵn trong môi trường này, nên **chưa kiểm thử hệ thống đầu-cuối**.
