# Bộ Công Cụ Đo Kiểm Sai Số LiDAR & Đánh Giá Chất Lượng SLAM

Thư mục `check_error/` chứa các kịch bản kiểm tra toàn diện sai số phần cứng LiDAR (YDLidar X3) và độ chính xác của bản đồ SLAM dành cho xe AGV.

---

## 🚀 Cách Chạy Nhanh Bằng Menu

Chạy lệnh sau trên terminal của Raspberry Pi:
```bash
python3 check_error/menu.py
```
Giao diện dòng lệnh sẽ xuất hiện cho phép bạn chọn chức năng đo mong muốn.

---

## 📋 Chi Tiết Từng Công Cụ Đo Kiểm

### 1. Đo sai số khoảng cách & độ rung tĩnh (`check_range_accuracy.py`)
- **Mục đích:** Đo xem ở khoảng cách cố định (ví dụ 1.0m, 2.0m, 3.0m), cảm biến LiDAR đo được bao nhiêu, sai lệch bao nhiêu mm và độ rung/nhiễu (jitter) là bao nhiêu.
- **Cách chuẩn bị:**
  - Đặt xe đứng yên, hướng LiDAR vuông góc vào một bức tường phẳng.
  - Dùng thước dây đo từ tâm LiDAR tới mặt tường: ví dụ $1.00\text{ m}$.
- **Lệnh chạy:**
  ```bash
  python3 check_error/check_range_accuracy.py --ref 1.0
  ```
- **Các thông số đầu ra:**
  - `Khoảng cách LiDAR đo được`: Giá trị trung bình của 100 vòng quét.
  - `Sai số tuyệt đối`: $d_{lidar} - d_{thực}$ (mm / cm).
  - `Sai số tương đối`: Tỷ lệ % sai lệch (chuẩn tốt là $< 2.0\%$).
  - `Độ rung / Nhiễu (Std Dev σ)`: Độ ổn định của tia (chuẩn tốt là $\pm 1 - 2\text{ cm}$).

---

### 2. Kiểm tra sức khỏe & chẩn đoán LiDAR (`check_lidar_health.py`)
- **Mục đích:** Đánh giá tình trạng hoạt động thực tế của cảm biến (motor, mắt quang, kết nối serial).
- **Lệnh chạy:**
  ```bash
  python3 check_error/check_lidar_health.py
  ```
- **Các thông số đầu ra:**
  - `Tần số quét thực tế (Hz)`: Chuẩn của YDLidar X3 là từ $7 - 10\text{ Hz}$.
  - `Tốc độ điểm (Point Rate)`: Số lượng điểm thu thập được mỗi giây (pts/s).
  - `Số điểm mỗi vòng`: Thường từ $400 - 550$ điểm/vòng.
  - `Góc trống / Điểm mù`: Phát hiện nếu LiDAR bị che khuất hoặc motor quay giật cục.
  - `Tỷ lệ tia nhiễu`: Tỷ lệ tia vọt/lỗi bị bộ lọc loại bỏ.

---

### 3. Đo sai số trôi dạt khép vòng SLAM (`check_loop_drift.py`)
- **Mục đích:** Đánh giá độ chính xác khi xe di chuyển một vòng quanh phòng và quay lại điểm xuất phát xem vị trí trên bản đồ có bị trôi lệch không.
- **Điều kiện:** Xe đang chạy hệ thống lái bằng lệnh `make terminal`.
- **Cách thực hiện:**
  1. Dán băng dính đánh dấu vạch đỗ xe ban đầu trên sàn.
  2. Mở terminal mới và chạy:
     ```bash
     python3 check_error/check_loop_drift.py
     ```
  3. Nhấn **ENTER** để bắt đầu.
  4. Lái xe chạy 1 vòng (quanh phòng hoặc hành lang, quãng đường $> 10\text{ m}$).
  5. Lái xe đỗ lại **chính xác vào vạch xuất phát ban đầu**.
  6. Nhấn **ENTER** để xem kết quả.
- **Tiêu chuẩn đánh giá:**
  - `Drift < 1.0%`: Rất xuất sắc.
  - `Drift 1.0% - 2.0%`: Đạt tiêu chuẩn AGV công nghiệp.
  - `Drift > 4.0%`: Cần kiểm tra lại trượt bánh hoặc bề mặt sàn.

---

### 4. Đo sai số kích thước bản đồ (`check_map_scale.py`)
- **Mục đích:** So sánh kích thước phòng trên bản đồ `/map` với kích thước thực tế đo bằng thước.
- **Cách thực hiện:**
  - Lái xe quét hoàn chỉnh căn phòng.
  - Chạy lệnh:
    ```bash
    python3 check_error/check_map_scale.py
    ```
  - Nhập chiều dài và chiều rộng thực tế của căn phòng đo bằng thước dây.
  - Script sẽ tính toán tỷ lệ co dãn, sai lệch kích thước phòng (cm và %).

---

### 5. Lái xe đi & Xe tự động quay về theo đường cũ (`auto_return.py`)
- **Mục đích:** Người dùng lái xe đi tự do, sau đó bấm ENTER để xe tự động chạy ngược lại đúng theo vết đường cũ, đỗ lại vạch xuất phát và xoay đúng góc hướng ban đầu.
- **Cách thực hiện:**
  1. Dán băng dính đánh dấu vạch đỗ xuất phát của xe trên sàn.
  2. Chạy lệnh:
     ```bash
     python3 check_error/auto_return.py
     ```
  3. Dùng phím mũi tên `↑/↓/←/→` để lái xe đi dạo quanh phòng (hệ thống tự động ghi nhận chuỗi tọa độ waypoint).
  4. Khi muốn xe tự quay về, nhấn **ENTER**.
  5. Xe sẽ tự xoay đầu, bám theo đúng lộ trình cũ, về đến vạch xuất phát, xoay về đúng góc ban đầu và dừng hẳn (`CMD,STOP`).
  6. Chương trình hiển thị báo cáo: sai số điểm đỗ (cm), sai số góc hướng (°), và tỷ lệ trôi dạt khép vòng (%).
  - *Lưu ý an toàn: Nhấn phím SPACE bất cứ lúc nào để dừng khẩn cấp.*
