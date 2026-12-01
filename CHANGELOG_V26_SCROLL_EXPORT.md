# V26 – Khôi phục cuộn giao diện và nâng cấp báo cáo thống kê

## Cải tiến giao diện
- Trang chủ chuyển thành khung có thể cuộn với các khu vực kết quả và lịch sử có chiều cao tối thiểu. Điều này giúp không cắt bảng khi cửa sổ nhỏ.
- Điều hướng sự kiện bánh xe chuột dựa trên vị trí con trỏ đến đúng CTkScrollableFrame, bao gồm khi con trỏ nằm trên nhãn/nút con. Hỗ trợ Windows MouseWheel và Linux Button-4/5.
- Không chiếm bánh xe chuột của bảng Treeview hay ô văn bản.
- Giữ nguyên thanh tác vụ cố định và các nút bắt đầu/dừng.

## Xuất báo cáo PRO
- Excel có thêm biểu đồ Top 10 nguồn nhận diện và phân bố lưu lượng theo giờ, tổng cộng 9 biểu đồ ở 8 worksheet.
- PDF có thêm trang phân tích: Top nguồn, phân bố lưu lượng theo giờ và nhóm biển số nếu có dữ liệu; thêm footer và số trang.
- Không biểu diễn dữ liệu toàn số 0 thành biểu đồ trống gây hiểu nhầm ở PDF.
- Các báo cáo được ghi vào đường dẫn tuyệt đối của `outputs` nằm bên trong thư mục dự án.
- Nguồn dữ liệu biểu đồ là các bản ghi SQL Server trong khoảng ngày đã chọn; không tự thêm dữ liệu giả.

## Giới hạn kiểm thử
- Đã kiểm tra cú pháp Python và xuất Excel/PDF/CSV bằng 3 bộ dữ liệu kiểm thử (đầy đủ, rỗng, thiếu phần dữ liệu).
- Chưa kiểm thử thao tác cuộn trực tiếp trên Windows và chưa kết nối đến SQL Server/GPU thực tế của người dùng.

## Chạy
- Trên máy đã cài: `RUN_APP.bat`.
- Máy mới: `SETUP_WINDOWS.bat`, sau đó thiết lập SQL Server theo tệp hướng dẫn.
