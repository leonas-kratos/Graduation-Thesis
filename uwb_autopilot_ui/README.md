# 🚗 UWB Autonomous Car Control Center (2D Waypoint Navigation)

Ứng dụng giao diện đồ họa (GUI) chạy trên máy tính (PC) kết nối trực tiếp với Raspberry Pi (`gialong-pi@100.76.225.127`) để điều khiển xe tự hành bám theo lộ trình vẽ trên không gian 2D UWB.

---

### ✨ Tính năng chính
1. **Thiết lập lộ trình linh hoạt**:
   - **Click chuột trực tiếp lên đồ thị 2D**:
     - **Chuột trái**: Thêm Waypoint tại vị trí click.
     - **Chuột phải**: Xóa Waypoint cuối cùng.
   - **Nhập liệu thủ công**: Nhập trực tiếp tọa độ $X, Y$ (mm) vào ô nhập liệu rồi bấm "Thêm điểm".
   - Quản lý danh sách điểm trong bảng: Xóa từng điểm chọn hoặc xóa toàn bộ.
2. **Hiển thị trực quan thời gian thực**:
   - Vẽ 4 UWB Anchors cố định trong không gian sân bãi (`0x1001` đến `0x1004`).
   - Đường lộ trình đã lên kế hoạch (Planned Path).
   - Vết di chuyển thực tế của xe (CNN-EKF Trajectory).
   - Icon xe và hướng mũi tên Yaw ($^{\circ}$) quay theo góc thực tế.
3. **Cấu hình tham số Pure Pursuit trực tiếp**:
   - Tốc độ tiến (`Speed` m/s).
   - Khoảng cách Look-ahead (`Lookahead` mm).
   - Tốc độ xoay tại góc (`Turn Speed` rad/s).
   - Bán kính rẽ góc (`Corner Radius` mm).
   - Chế độ lặp lại khép kín (`Loop`) hoặc Chạy thử không xe (`--no-robot`).
4. **Điều khiển & Giám sát từ xa (SSH & UDP Telemetry)**:
   - Nút **▶️ START XE CHẠY LỘ TRÌNH**: Tự động SSH vào Pi, khởi chạy `autopilot_cnnekf.py` với danh sách waypoints bạn đã chọn.
   - Nút **🛑 DỪNG KHẨN CẤP**: Gửi tín hiệu dừng xe ngay lập tức qua Pi (`pkill -2 / send_stop`).
   - Console log hiển thị trực tiếp dữ liệu output từ Pi theo thời gian thực.

---

### 🚀 Cách chạy chương trình trên PC

#### 1. Chế độ Điều khiển toàn diện (Full Control Panel & SSH tới Pi):
Mở Terminal và chạy:
```bash
bash run_ui.sh
# hoặc: python3 app.py
```

#### 2. Chế độ CHỈ HIỆN UI (Only UI - Monitor & Viewer Mode):
Chế độ này chỉ mở UI để giám sát. Không tự động can thiệp SSH hay điều khiển xe. Khi Pi có chạy (realtime định vị hoặc autopilot), UI sẽ tự động bắt gói tin UDP và vẽ vị trí $(X, Y)$ của thuật toán chính (CNN-EKF / EKF / LSE) lên đồ thị.
```bash
bash run_only_ui.sh
# hoặc: python3 only_ui.py
```
*Trên Raspberry Pi, chỉ cần chạy bình thường (IP `100.68.95.86` đã được gán làm mặc định):*
```bash
python3 realtime_cnnekf.py
# hoặc:
python3 autopilot_cnnekf.py --traj realtime
```
*(Không cần phải gõ thêm `--ui-telemetry-host 100.68.95.86` nữa vì code trên Pi đã tự động bắn UDP về PC!)*
