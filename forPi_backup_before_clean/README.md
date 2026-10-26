# HƯỚNG DẪN CHẠY TỪNG THUẬT TOÁN ĐỊNH VỊ REALTIME TRÊN PI 4 (`forPi`)

Thư mục này đã được chia tách thành **từng file script độc lập** cho từng thuật toán để bạn có thể chạy so sánh và kiểm chứng thực nghiệm riêng rẽ từng cái một. Mỗi script đều:
- Tự động nhận diện 2 cổng COM (Robot STM32 và DWM1001 UWB).
- Đầu ra in trực tiếp nổi bật: **`X: ... mm, Y: ... mm`**.
- Mặc định **tự động lưu toàn bộ dữ liệu vào file CSV**.
- Tối ưu hóa **Pure NumPy 100%**, khởi động trong 0.05s, chạy siêu mượt trên **Raspberry Pi 4 (glpi4)**.

---

## 1. Danh sách các script độc lập trong `forPi/`

| File Script | Thuật toán định vị | Mô tả & Đặc điểm | File CSV sinh ra |
| :--- | :--- | :--- | :--- |
| **`realtime_lse.py`** | **LSE Multilateration** | Định vị hình học thuần từ cự ly UWB thô (chưa bù AI). | `lse_online_*.csv` |
| **`realtime_ai_lse.py`** | **AI-Corrected LSE** | Tiny 1D-CNN (57D) bù trừ Range Bias $\hat{b}_i$ $\rightarrow$ giải LSE. | `ai_lse_online_*.csv` |
| **`realtime_ekf.py`** | **Baseline EKF** | Bộ lọc EKF tích hợp Odometry ($V$) + IMU ($\theta$) trên cự ly thô. | `ekf_online_*.csv` |
| **`realtime_fgoekf.py`** | **FGO-EKF (Đề xuất)** | Tiny 1D-CNN (57D) + Factor Graph Optimization + EKF Sensor Fusion. | `fgoekf_online_*.csv` |

---

## 2. Hướng dẫn chạy từng thuật toán trên Raspberry Pi 4

Di chuyển vào thư mục trên Pi:
```bash
cd forPi   # hoặc ~/uwb/uwb_robot_localization/leonas/forPi
```

### 1) Chạy thuật toán LSE thuần:
```bash
python realtime_lse.py
```
*Đầu ra console mẫu:*
```text
[18:08:24.01] [LSE #10 - 45.2Hz]  X:  6411.9 mm ( 6.41 m)  |  Y:   484.4 mm ( 0.48 m)
      Khoảng cách đo: 0x1001: 7017mm | 0x1002: 8311mm | 0x1003: 6810mm | 0x1004: 4278mm
```

---

### 2) Chạy thuật toán AI-Corrected LSE (Bù Range Bias qua Tiny 1D-CNN):
```bash
python realtime_ai_lse.py
```
*Đầu ra console mẫu:*
```text
[18:08:25.12] [AI-LSE #9 - 53.6Hz]  X:  6336.8 mm ( 6.34 m)  |  Y:  1004.7 mm ( 1.00 m)
      Cự ly sau bù AI: 0x1001: 6622mm (b=+395) | 0x1002: 7931mm (b=+399) | 0x1003: 6391mm (b=+419)
```

---

### 3) Chạy thuật toán Baseline EKF (Odometry + IMU + UWB thô):
```bash
python realtime_ekf.py
```
*Đầu ra console mẫu:*
```text
[18:08:27.08] [EKF #1 - 47.8Hz]  X:  6456.0 mm ( 6.46 m)  |  Y:   503.3 mm ( 0.50 m)
      Khoảng cách ước lượng Tag->Anchor: 0x1001: 6476mm | 0x1002: 8420mm | 0x1003: 6596mm | 0x1004: 3813mm
```

---

### 4) Chạy thuật toán đề xuất hoàn chỉnh FGO-EKF:
```bash
python realtime_fgoekf.py
```
*Đầu ra console mẫu:*
```text
[18:08:28.75] [FGO-EKF #1 - 48.4Hz]  X:  6263.3 mm ( 6.26 m)  |  Y:  1133.7 mm ( 1.13 m)
      Khoảng cách ước lượng Tag->Anchor: 0x1001: 6365mm | 0x1002: 7876mm | 0x1003: 6212mm | 0x1004: 4131mm
```

---

## 3. Các phím tắt điều khiển xe trong lúc chạy (Keyboard Control)
Mọi script trên đều hỗ trợ điều khiển xe trực tiếp bằng bàn phím terminal:
- `[Space]` : DỪNG XE / TIẾP TỤC CHẠY
- `[b]` / `[B]` : QUAY TRÁI 90°
- `[u]` / `[j]` : Tăng / Giảm tốc độ bánh Trái (TRIM PWM)
- `[o]` / `[l]` : Tăng / Giảm tốc độ bánh Phải (TRIM PWM)
- `[k]` : Reset TRIM vi sai về 0
- `[s]` / `[S]` : DỪNG HẲN XE & LƯU FILE CSV AN TOÀN

---

## 4. Tùy chọn dòng lệnh hữu ích (dùng chung cho cả 4 script)
- Đặt tên file CSV riêng:
  ```bash
  python realtime_fgoekf.py -o ket_qua_fgoekf_lan1.csv
  ```
- Chỉ định cổng COM thủ công:
  ```bash
  python realtime_fgoekf.py --cir-port /dev/ttyACM1 --robot-port /dev/ttyACM0
  ```
- Chạy không có xe robot (chế độ UWB độc lập):
  ```bash
  python realtime_fgoekf.py --no-robot
  ```
- Replay giả lập từ file đo có sẵn (không cần cắm phần cứng):
  ```bash
  python realtime_fgoekf.py --sim ../Data/Moving/Square_315G2_2400x3618mm.csv
  ```
