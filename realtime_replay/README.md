# REAL-TIME REPLAY SYSTEM (FGO-EKF INDOOR LOCALIZATION)

Hệ thống phát lại và chạy thực nghiệm **thời gian thực (Online Streaming Replay)** cho thuật toán đề xuất **FGO-EKF** (Factor Graph Optimization + Extended Kalman Filter kết hợp Tiny 1D-CNN khử sai số NLOS).

---

## 1. Cấu trúc thư mục

```
realtime_replay/
├── engine.py                  # AI Inference (Pure NumPy Tiny 1D-CNN) & Online FGO-EKF Tracker
├── replay_streamer.py         # Bộ phát dữ liệu mô phỏng luồng phần cứng UWB & Odometry theo chu kỳ (20 Hz)
├── run_realtime_replay.py     # Script chính chạy phiên bản Realtime trên CLI (in kết quả live + đo latency)
├── run_realtime_visualizer.py # Giao diện trực quan hóa 2D đồ họa thời gian thực (Live 2D Animation GUI)
├── run.sh                     # Script Bash 1-click tiện ích chạy nhanh các quỹ đạo
├── setup.txt                  # Tọa độ 4 Anchor phòng thí nghiệm
├── models/
│   ├── fgo_ekf_weights_numpy.npz # Trọng số Pure NumPy tối ưu siêu nhẹ (<10k tham số)
│   ├── fgo_ekf_tiny_cnn.keras    # Model TensorFlow/Keras
│   └── scaler_57d.pkl            # StandardScaler chuẩn hóa 57 đặc trưng
└── results/                   # Thư mục tự động lưu kết quả CSV và ảnh demo
```

---

## 2. Các tính năng nổi bật

1. **Pure Online Streaming (Không rò rỉ tương lai)**:
   - Dữ liệu được gom và phát theo từng chu kỳ đo thực tế (chu kỳ 4 anchor, tần số thực nghiệm $f_s \approx 20\text{ Hz}$, $dt \approx 50\text{ ms}$).
   - Thuật toán tiếp nhận packet theo luồng tuần tự, không tải trước toàn bộ chuỗi di chuyển.

2. **Siêu nhẹ & Tối ưu thời gian thực**:
   - Sử dụng mô hình **Tiny 1D-CNN** (< 10,000 tham số) viết bằng Pure NumPy, không tốn tài nguyên runtime của TensorFlow.
   - Thời gian suy luận AI: **~ 6.0 ms** cho toàn bộ 4 Anchors.
   - Thời gian tối ưu FGO-EKF cửa sổ trượt ($W=5$): **~ 3.2 ms**.
   - **Tổng độ trễ xử lý (Latency)**: $\approx \mathbf{9.2\text{ ms}}$ mỗi chu kỳ, hoàn toàn đáp ứng thời gian thực cho chu kỳ $50\text{ ms}$ (chỉ tiêu tốn ~18.4% quỹ thời gian CPU).

3. **Giao diện trực quan 2D**:
   - Bản đồ tọa độ phòng, hiển thị vị trí 4 Anchor, tia phát sóng UWB, vết di chuyển của Robot Tag và bảng thông số HUD thời gian thực (Tọa độ, Vận tốc, Góc lái, GDOP, Latency).

---

## 3. Hướng dẫn chạy

### Cách 1: Sử dụng script tiện ích 1-click `run.sh`

```bash
# 1. Chạy trên quỹ đạo Board_Rectangle (bị bảng gỗ che khuất NLOS nặng nhất)
./realtime_replay/run.sh board

# 2. Chạy trên quỹ đạo Rectangle (chu vi lớn 8.3m x 3.6m)
./realtime_replay/run.sh rect

# 3. Chạy trên quỹ đạo Square (hình vuông 2.4m x 3.6m)
./realtime_replay/run.sh square

# 4. Chạy Benchmark đo độ trễ latency tối đa (không sleep)
./realtime_replay/run.sh bench

# 5. Mở giao diện đồ họa 2D trực quan thời gian thực
./realtime_replay/run.sh gui
```

### Cách 2: Tùy biến tham số dòng lệnh qua Python

```bash
# Chạy với tần số tùy chỉnh (ví dụ 30 Hz, cửa sổ FGO W=5)
.venv/bin/python realtime_replay/run_realtime_replay.py \
    --csv Data/Moving/Moving_Rectangle_Board_3and4.csv \
    --fps 20.0 \
    --speed 1.0 \
    --window 5

# Lưu ảnh trực quan hóa không cần màn hình đồ họa (Headless mode)
.venv/bin/python realtime_replay/run_realtime_visualizer.py \
    --headless \
    --fps 0 \
    --save-anim realtime_replay/results/visualizer_demo.png
```
