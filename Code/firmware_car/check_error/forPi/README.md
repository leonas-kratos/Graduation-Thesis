# HƯỚNG DẪN CHẠY CÁC THUẬT TOÁN ĐỊNH VỊ REALTIME TRÊN PI 4 (`forPi`)

Thư mục này chứa 3 chương trình định vị thời gian thực chuẩn hóa cho Khóa luận tốt nghiệp (KLTN):

| Tên File Script | Thuật toán định vị | Chi tiết & Đặc điểm |
| :--- | :--- | :--- |
| **`realtime_fgoekf.py`** | **FGO-EKF (Đề xuất)** | Tiny 1D-CNN (57D) + Covariance thích nghi 3 tầng + Cửa sổ trượt FGO $N=4$ neo EKF bằng Gauss-Newton. |
| **`realtime_cnnekf.py`** | **CNN-EKF (Đối chuẩn)** | Tiny 1D-CNN (57D) bù Range Bias $\hat{b}_i$ + Covariance thích nghi + Sensor Fusion EKF (không có FGO). |
| **`realtime_ekf.py`** | **Baseline EKF (Đối chuẩn)** | Cự ly đo UWB thô (không bù CNN) + Sensor Fusion Odometry/IMU EKF. |

---

## 1. Đặc điểm chung của cả 3 script
- **Độ cao Anchor mặc định $H = 1200\text{ mm}$**: Tự động chiếu Pythagoras $r_{\text{2D}} = \sqrt{\max(10, r_{\text{3D}}^2 - 1200^2)}$ trước khi tính toán.
- **Khóa vị trí tức thì bằng 4-Anchor LSE**: Dùng đầy đủ 6 phương trình đối xứng $C(4,2)$ của cả 4 anchor để khóa ngay vị trí xuất phát từ chu kỳ đầu tiên ($t = 0$), triệt tiêu hoàn toàn sai số khởi tạo.
- **Tự động nhận diện phần cứng trên xe**:
  - Cổng UWB CIR: `/dev/ttyACM0` @ `921600` baud
  - Cổng Robot STM32: `/dev/ttyUSB0` @ `1500000` baud
- **Đầu ra**: Hiển thị liên tục trên màn hình `X: ... mm (... m) | Y: ... mm (... m) | LSE: (... m, ... m)`.
- **Dừng an toàn qua `Ctrl + C`**: Tự động lưu toàn bộ dữ liệu ra file `.csv` và xuất bảng tổng kết tọa độ kết thúc.

---

## 2. Cách chạy trên Raspberry Pi 4

```bash
cd ~/uwb/uwb_robot_localization/leonas/CAR/bing/check_error

# 1) Chạy thuật toán đề xuất FGO-EKF:
python3 realtime_fgoekf.py -o fgo_ekf_result.csv

# 2) Chạy thuật toán đối chuẩn CNN-EKF:
python3 realtime_cnnekf.py -o cnn_ekf_result.csv

# 3) Chạy thuật toán đối chuẩn Baseline EKF (không CNN):
python3 realtime_ekf.py -o ekf_result.csv
```
Khi muốn kết thúc đo, nhấn **`Ctrl + C`**.
