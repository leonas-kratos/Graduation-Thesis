# HƯỚNG DẪN CHẠY CÁC THUẬT TOÁN ĐỊNH VỊ REALTIME TRÊN PI 4 (`forPi`)

Thư mục này chứa 3 chương trình định vị thời gian thực chuẩn hóa cho Khóa luận tốt nghiệp (KLTN), tích hợp sẵn tính năng **lái xe trực tiếp bằng bàn phím (Keyboard Teleoperation)**:

| Tên File Script | Thuật toán định vị | Chi tiết & Đặc điểm |
| :--- | :--- | :--- |
| **`realtime_fgoekf.py`** | **FGO-EKF (Đề xuất)** | Tiny 1D-CNN (57D) + Covariance thích nghi 3 tầng + Cửa sổ trượt FGO $N=4$ neo EKF bằng Gauss-Newton. |
| **`ablation_classification_study.py`** | **Ablation Phân loại (Classification)** | Bóc tách toàn diện vai trò của nhánh phân loại NLOS (Dual-task vs Regression-only w/o classification). |
| **`realtime_cnnekf.py`** | **CNN-EKF (Đề xuất)** | Tiny 1D-CNN (57D) bù Range Bias $\hat{b}_i$ + Covariance thích nghi $p_{\text{LOS}}$ + Sensor Fusion EKF (hỗ trợ cờ `--no-classify`). |
| **`realtime_ekf.py`** | **Baseline EKF (Đối chuẩn)** | Cự ly đo UWB thô (không bù CNN) + Sensor Fusion Odometry/IMU EKF. |

---

## 1. Tính năng điều khiển xe (Keyboard Teleoperation)
Cả 3 chương trình đều tích hợp luồng điều khiển xe trực tiếp không độ trễ trong khi định vị:
- **Phím điều khiển**:
  - `[↑]` hoặc `[W]`: **Tiến** (Mặc định `0.36 m/s`)
  - `[↓]` hoặc `[S]`: **Lùi** (Mặc định `-0.36 m/s`)
  - `[←]` hoặc `[A]`: **Xoay trái** (Mặc định `1.80 rad/s`)
  - `[→]` hoặc `[D]`: **Xoay phải** (Mặc định `-1.80 rad/s`)
  - `[+]` / `[-]`: **Tăng / Giảm tốc độ tiến lùi tức thì** (±0.04 m/s mỗi lần ấn)
  - `[]]` / `[[]`: **Tăng / Giảm tốc độ xoay tức thì** (±0.20 rad/s mỗi lần ấn)
  - `[Space]`       : **Phanh dừng xe khẩn cấp** (`CMD,STOP`)
  - `[Q]` / `[Ctrl+C]`: **Dừng xe an toàn, thoát chương trình và lưu CSV**
- **Cơ chế Command Lease (0.45s)**: Giữ phím để xe di chuyển liên tục; khi thả phím xe sẽ tự động giảm tốc và hãm dừng sau 0.45s để đảm bảo an toàn va chạm.
- **Tùy chỉnh tốc độ qua tham số dòng lệnh**:
  - `--speed 0.36`: Đặt tốc độ tiến/lùi (m/s, mặc định `0.36`)
  - `--turn 1.80`: Đặt tốc độ xoay (rad/s, mặc định `1.80`)
  - `--no-teleop`: Tắt tính năng điều khiển xe nếu chỉ muốn ghi dữ liệu thụ động.

---

## 2. Đặc điểm kỹ thuật thuật toán
- **Độ cao Anchor mặc định $H = 1200\text{ mm}$**: Tự động chiếu Pythagoras $r_{\text{2D}} = \sqrt{\max(10, r_{\text{3D}}^2 - 1200^2)}$ trước khi tính toán.
- **Khóa vị trí tức thì bằng 4-Anchor LSE**: Dùng đầy đủ 6 phương trình đối xứng $C(4,2)$ của cả 4 anchor để khóa ngay vị trí xuất phát từ chu kỳ đầu tiên ($t = 0$), triệt tiêu hoàn toàn sai số khởi tạo.
- **Tự động nhận diện phần cứng trên xe**:
  - Cổng UWB CIR: `/dev/ttyACM0` @ `921600` baud
  - Cổng Robot STM32: `/dev/ttyUSB0` @ `1500000` baud
- **Đầu ra Console**: Hiển thị liên tục trên màn hình trạng thái lái `[TIẾN/LÙI/DỪNG]` và tọa độ `X: ... mm (... m) | Y: ... mm (... m) | LSE: (... m, ... m)`.

---

## 3. Cách chạy trên Raspberry Pi 4

```bash
cd ~/uwb/uwb_robot_localization/leonas/forPi

# 1) Chạy thuật toán đề xuất FGO-EKF (mặc định tiến 0.36 m/s, xoay 1.80 rad/s):
python3 realtime_fgoekf.py -o fgo_ekf_result.csv

# 2) Chạy thuật toán đối chuẩn CNN-EKF:
python3 realtime_cnnekf.py -o cnn_ekf_result.csv

# 3) Chạy thuật toán đối chuẩn Baseline EKF (không CNN):
python3 realtime_ekf.py -o ekf_result.csv
```
Khi muốn kết thúc đo, nhấn **`Q`** hoặc **`Ctrl + C`**. Toàn bộ dữ liệu tọa độ và CIR sẽ được lưu đầy đủ vào file `.csv`.
