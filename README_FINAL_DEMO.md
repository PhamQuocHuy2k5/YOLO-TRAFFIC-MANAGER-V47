# YOLO TRAFFIC MANAGER – FINAL DEMO BẢN TÍCH HỢP MODEL CÓ KIỂM CHỨNG NGUỒN

**Bắt đầu ở đây:** `HUONG_DAN_CHAY_FINAL_DEMO_1_LAN.md`.

- Cài & chạy bằng `BAT_DAU_1_LAN.cmd` hoặc `TU_DONG_KIEM_TRA_VA_CHAY.ps1 -TryRecoverModels -InstallVerifiedModels -ReadOnlySqlProbe`.
- Từ V47 Final Demo trước: giữ UI, tracking, ANPR nhiều xe, OCR nhiều biến thể, làn/vạch, SQL/export; bảo vệ tác vụ khi model mũ hay điện thoại không sẵn sàng.
- **Không huấn luyện thủ công**: dùng weights công khai. Installer ưu tiên checkpoint biển số Việt Nam (chỉ phát hiện vùng biển), mũ nhị phân, YOLO11 COCO.
- Không có trọng số trong ZIP. Internet cần cho lần cài đầu; ảnh/video test thực tế và GPU trên Windows chưa kiểm chứng.
- Mô-đun điện thoại cần model chuyên biệt; chưa có, tắt mặc định. Nhận diện biển báo đã bỏ khỏi giao diện. Mũ hai lớp không đủ phân biệt mũ bảo hiểm với nón vải.
- `MODEL_SOURCES.md`: xuất xứ/checksum/license, cảnh báo `.pt`.
- `BAO_CAO_KIEM_THU_FINAL_DEMO.md`: 203/203 tests qua logic, những giới hạn còn lại.

Vui lòng không coi các unit test hoặc số liệu card tác giả là bằng chứng tăng độ chính xác trên video của riêng bạn.
