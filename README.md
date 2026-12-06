# Graduation Thesis: UWB NLOS Identification & Mitigation with Tiny CNN-EKF

> **Đồ án tốt nghiệp / Luận văn tốt nghiệp**  
> **Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)**  
> **Đề tài:** Nghiên cứu và triển khai hệ thống định vị thời gian thực UWB chính xác cao kết hợp học sâu Tiny 1D-CNN và bộ lọc Kalman mở rộng thích nghi (CNN-EKF) trên xe tự hành AMR.

---

## Mục lục (Table of Contents)

1. [Giới thiệu chung](#1-giới-thiệu-chung)
2. [Cấu trúc mã nguồn](#2-cấu-trúc-mã-nguồn)
3. [Tập dữ liệu & Cấu hình đặc trưng (57D)](#3-tập-dữ-liệu--cấu-hình-đặc-trưng-57d)
4. [Tổng hợp kết quả nghiên cứu trong khóa luận](#4-tổng-hợp-kết-quả-nghiên-cứu-trong-khóa-luận)
   - [4.1. Kết quả nhận dạng & phân loại môi trường (Classification)](#41-kết-quả-nhận-dạng--phân-loại-môi-trường-classification)
   - [4.2. Kết quả đánh giá hiệu chỉnh sai số trên 3 kịch bản quỹ đạo (Contour Error)](#42-kết-quả-đánh-giá-hiệu-chỉnh-sai-số-trên-3-kịch-bản-quỹ-đạo-contour-error)
   - [4.3. Kết quả thực nghiệm định vị thời gian thực trên xe AMR (Realtime)](#43-kết-quả-thực-nghiệm-định-vị-thời-gian-thực-trên-xe-amr-realtime)
   - [4.4. Bảng tổng hợp so sánh các thuật toán](#44-bảng-tổng-hợp-so-sánh-các-thuật-toán)
5. [Hướng dẫn chạy code](#5-hướng-dẫn-chạy-code)
   - [5.1. Cài đặt môi trường](#51-cài-đặt-môi-trường)
   - [5.2. Huấn luyện mô hình phân loại (Classification)](#52-huấn-luyện-mô-hình-phân-loại-classification)
   - [5.3. Huấn luyện & Đánh giá bám quỹ đạo / Hiệu chỉnh bias (Evaluation Pipeline)](#53-huấn-luyện--đánh-giá-bám-quỹ-đạo--hiệu-chỉnh-bias-evaluation-pipeline)
   - [5.4. Chạy thời gian thực trên Raspberry Pi (forPi)](#54-chạy-thời-gian-thực-trên-raspberry-pi-forpi)

---

## 1. Giới thiệu chung

Tín hiệu UWB (Ultra-Wideband) mang lại khả năng định vị chính xác ở mức centimet trong điều kiện tầm nhìn thẳng (LOS). Tuy nhiên, trong môi trường trong nhà phức tạp, hiện tượng che khuất phi tầm nhìn (NLOS) do tường, bảng kim loại, mặt bàn gỗ/kim loại gây trễ xung và biến dạng đáp ứng xung kênh truyền (CIR), dẫn đến sai số cự ly (range bias) lớn từ hàng chục đến hàng trăm centimet.

Hệ thống đề xuất trong đồ án giải quyết vấn đề trên bằng kiến trúc 2 tầng nhẹ (Tiny Footprint) phù hợp triển khai trực tiếp trên thiết bị nhúng (Raspberry Pi 4 / STM32):
1. **Tiny 1D-CNN (<10k - 16k tham số)**: Khai thác hình thái xung CIR (50 mẫu xung quanh First Path) kết hợp 7 tham số kênh vật lý (PHY) để đồng thời phân loại môi trường (LOS, Bảng, Bàn) và ước lượng bù sai số cự ly (Range Bias Mitigation) với hàm mất mát Huber.
2. **Sensor Fusion EKF thích nghi ($R$ adaptive)**: Tích hợp phép đo khoảng cách đã hiệu chỉnh cùng Odometry (Encoder bánh xe) và IMU, tự động điều chỉnh ma trận hiệp phương sai đo $R$ dựa trên độ tin cậy và sự đồng thuận giữa các Anchor (LOS-Prioritized Anchor Consensus).

---

## 2. Cấu trúc mã nguồn

```text
Graduation-Thesis/
├── configs/                       # Cấu hình YAML (data, model, train) khớp 100% với code
├── data/                          # Bộ dữ liệu thực nghiệm CIR thu thập tại phòng 315G2
│   ├── raw/                       # Dữ liệu thô gốc (Day1/, Day2/, Moving/, Static_With_GT/)
│   ├── processed/                 # Dữ liệu tiền xử lý
│   └── splits/                    # Phép chia đóng băng (.npz)
├── src/uwb_localization/          # Gói Python chính
│   └── data/split_io.py           # Thư viện xử lý CIR, trích xuất đặc trưng 57D & phân chia dataset
├── experiments/                   # Kịch bản huấn luyện & đánh giá
│   ├── train_model.py             # Script huấn luyện mạng Tiny 1D-CNN phân loại môi trường
│   └── eval_pipeline.py           # Pipeline đánh giá hoàn chỉnh: Train Tiny CNN bias, LSE, EKF, CNN-EKF
├── hardware/                      # Mã nguồn phần cứng, nhúng và giao diện điều khiển
│   ├── dwm1001_uwb/               # Firmware UWB DWM1001C (CIR_SYSTEM / dwm1001-examples)
│   ├── stm32_car_firmware/        # Firmware STM32F446RE & micro-ROS cho xe AMR
│   ├── car_tools/                 # Công cụ chẩn đoán, ghi quỹ đạo & nạp mạch xe
│   ├── pi_runtime/                # Mã nguồn triển khai thời gian thực trên Raspberry Pi 4 (copy độc lập, không cần TF)
│   │   ├── realtime_cnnekf.py     # Định vị thời gian thực CNN-EKF (R adaptive)
│   │   ├── realtime_cnnekfconst.py# Định vị thời gian thực CNN-EKF (R cố định)
│   │   ├── realtime_ekf.py        # Định vị thời gian thực EKF cơ bản
│   │   ├── realtime_lse.py        # Định vị thời gian thực LSE thuần
│   │   ├── autopilot_cnnekf.py    # Module điều khiển xe tự hành bám quỹ đạo kết hợp tránh vật cản
│   │   ├── uwb_common.py          # Thư viện giao tiếp UWB Serial, giải mã CIR & TinyCNNNumpyEngine
│   │   ├── models/                # Bộ trọng số standalone cho Pi 4 (.keras, .tflite, .npz, .pkl)
│   │   └── mobile_webapp/         # WebApp điều khiển xe trên điện thoại
│   └── desktop_ui/                # Giao diện PyQt5 điều khiển & giám sát xe trên PC
├── outputs/                       # Kết quả thực nghiệm & checkpoints mô hình
│   ├── checkpoints/               # Bộ trọng số mô hình chuẩn (.keras, .tflite, .npz, .pkl, CHECKSUMS.sha256)
│   ├── figures/                   # Biểu đồ xuất tự động
│   ├── results/                   # Kết quả huấn luyện & đánh giá offline
│   └── tables/                    # Bảng tổng hợp số liệu
├── paper/                         # Toàn bộ tài liệu khóa luận, source LaTeX & các bài báo công bố
├── tests/                         # Bộ kiểm thử tự động (pytest / unittest)
├── archive/                       # Lưu trữ các bản backup/copy cũ giữ nguyên lịch sử
├── Makefile                       # Trình chạy lệnh thống nhất
├── pyproject.toml                 # Cấu hình đóng gói Python (uwb_localization)
└── README.md                      # Tài liệu tổng quan dự án
```

---

## 3. Tập dữ liệu & Cấu hình đặc trưng (57D)

Hệ thống trích xuất vector đặc trưng **57 chiều (57D)** từ tín hiệu UWB DW1000/DW3000:
- **50 mẫu CIR**: Cửa sổ xung quanh vị trí đường trực tiếp First Path: $\text{CIR}[\text{FP\_IDX} - 2 \dots \text{FP\_IDX} + 47]$.
- **7 đặc trưng vật lý (PHY)**:
  1. `range`: Khoảng cách đo được thô (mm).
  2. `MAX_NOISE`: Độ lớn nhiễu nền cực đại.
  3. `STDEV_NOISE`: Độ lệch chuẩn nhiễu nền.
  4. `FP_AMP1`: Biên độ đỉnh First Path điểm 1.
  5. `FP_AMP2`: Biên độ đỉnh First Path điểm 2.
  6. `FP_AMP3`: Biên độ đỉnh First Path điểm 3.
  7. `CIR_PWR`: Tổng công suất tín hiệu kênh CIR nhận được.

---

## 4. Tổng hợp kết quả nghiên cứu trong khóa luận

### 4.1. Kết quả nhận dạng & phân loại môi trường (Classification)

Mô hình **Tiny 1D-CNN** phân loại 3 lớp môi trường chính (LOS, Bảng, Bàn) được huấn luyện trên 60.000 mẫu dữ liệu thu thập qua 2 đợt đo độc lập (tỷ lệ Train:Val:Test = 60:20:20).

*Bảng: Các chỉ số đánh giá mô hình phân loại trên tập kiểm thử (Trích Bảng 3.2 Khóa luận)*

| Lớp đối tượng | Precision (%) | Recall (%) | F1-score (%) |
| :--- | :---: | :---: | :---: |
| **LOS** | 92,60 | 94,53 | 93,55 |
| **Bảng** | 95,50 | 93,40 | 94,44 |
| **Bàn** | 92,31 | 92,43 | 92,37 |
| **Trung bình** | **93,47** | **93,45** | **93,45** |

- F1-score trung bình đạt **93,45%**, chứng minh mạng Tiny CNN nhận diện chính xác các nguồn tán xạ gây trễ mà không cần mô hình phức tạp.

---

### 4.2. Kết quả đánh giá hiệu chỉnh sai số trên 3 kịch bản quỹ đạo (Contour Error)

Mô hình Tiny CNN học bù sai số cự ly trực tiếp từ kịch bản **Đi thẳng** (bù sai số tự động kết hợp Odometry nội suy theo hàm Huber $\delta = 100\text{ mm}$), sau đó kiểm thử tổng quát hóa trên **3 kịch bản quỹ đạo chưa từng xuất hiện trong tập huấn luyện**:
1. **Quanh bàn nhỏ (Square - $2400 \times 3618\text{ mm}$)**
2. **Quanh bàn lớn (Rectangle - $8294 \times 3609\text{ mm}$)**
3. **Đi cả phòng (Board Rectangle - không gian có vật cản phức tạp)**

*Bảng: Kết quả đánh giá sai số bám đường (Contour Error) trên 3 kịch bản kiểm thử (Trích Bảng 3.4 Khóa luận)*

| Kịch bản quỹ đạo | Phương pháp | RMSE (mm) | P90 (mm) | Max (mm) | Mức cải thiện RMSE so với LSE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Quanh bàn nhỏ** | LSE thuần | 262,33 | 384,83 | 1360,91 | — |
| *(Square)* | CNN-LSE | 146,34 | 221,65 | 805,69 | 44,2% |
| | EKF (UWB + Odom/IMU) | 210,27 | 317,24 | 638,97 | 19,8% |
| | CNN-EKF ($R$ const) | 98,08 | 153,56 | 376,21 | 62,6% |
| | **CNN-EKF ($R$ adaptive)** | **90,83** | **144,54** | **278,18** | **65,4%** |
| **Quanh bàn lớn** | LSE thuần | 309,97 | 469,71 | 1692,04 | — |
| *(Rectangle)* | CNN-LSE | 168,79 | 265,18 | 900,48 | 45,5% |
| | EKF (UWB + Odom/IMU) | 272,11 | 389,11 | 1114,42 | 12,2% |
| | CNN-EKF ($R$ const) | 133,01 | 193,52 | 624,02 | 57,1% |
| | **CNN-EKF ($R$ adaptive)** | **129,54** | **187,76** | **607,17** | **58,2%** |
| **Đi cả phòng** | LSE thuần | 237,73 | 396,97 | 1071,08 | — |
| *(Board Rectangle)*| CNN-LSE | 157,09 | 259,94 | 602,26 | 33,9% |
| | EKF (UWB + Odom/IMU) | 194,68 | 320,03 | 519,64 | 18,1% |
| | CNN-EKF ($R$ const) | 123,77 | 221,81 | 319,24 | 47,9% |
| | **CNN-EKF ($R$ adaptive)** | **118,10** | **217,00** | **287,45** | **50,3%** |

---

### 4.3. Kết quả thực nghiệm định vị thời gian thực trên xe AMR (Realtime)

Hệ thống được thử nghiệm thực tế trên xe AMR di chuyển theo quỹ đạo hình chữ nhật khép kín kích thước $8610 \times 3180\text{ mm}$ tại phòng 315-G2 (xuất phát từ tọa độ $(301, 789)\text{ mm}$). Mỗi phương pháp chạy lặp lại 3 phiên độc lập trên vi máy tính Raspberry Pi 4.

*Bảng: Kết quả đánh giá định vị trong điều kiện thời gian thực (Trích Bảng 3.5 Khóa luận)*

| Thuật toán | RMSE (cm) | Mean (cm) | Median (cm) | P95 (cm) | Max (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN LSE** | $13.75 \pm 0.64$ | $10.55 \pm 0.31$ | $8.80 \pm 0.18$ | $26.70 \pm 1.43$ | $74.35 \pm 5.97$ |
| **CNN EKF ($R$ const)** | $8.00 \pm 0.49$ | $6.60 \pm 0.20$ | $5.70 \pm 0.12$ | $15.30 \pm 0.45$ | $28.80 \pm 6.34$ |
| **CNN EKF ($R$ adaptive)** | **$6.50 \pm 0.15$** | **$5.00 \pm 0.21$** | **$4.00 \pm 0.36$** | **$13.00 \pm 0.90$** | **$21.30 \pm 2.93$** |

---

### 4.4. Bảng tổng hợp so sánh các thuật toán

*Bảng so sánh tổng quan hiệu năng, đặc điểm kỹ thuật và độ phức tạp tính toán giữa các phương pháp:*

| Tiêu chí | LSE thuần | EKF (UWB + Odom) | CNN-LSE | CNN-EKF ($R$ const) | CNN-EKF ($R$ adaptive) *(Đề xuất)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Độ chính xác Contour (RMSE TB)** | ~270.0 mm | ~225.7 mm | ~157.4 mm | ~118.3 mm | **112.8 mm** |
| **Độ chính xác Realtime (RMSE AMR)**| — | — | $13.75\text{ cm}$ | $8.00\text{ cm}$ | **$6.50\text{ cm}$** |
| **P95 Sai số Realtime** | — | — | $26.70\text{ cm}$ | $15.30\text{ cm}$ | **$13.00\text{ cm}$** |
| **Bù sai số cự ly CIR (Bias Mitigation)**| ❌ Không | ❌ Không | ✅ Tiny 1D-CNN | ✅ Tiny 1D-CNN | ✅ Tiny 1D-CNN |
| **Hợp nhất cảm biến (Sensor Fusion)** | ❌ Không | ✅ Odom + IMU | ❌ Không | ✅ Odom + IMU | ✅ Odom + IMU |
| **Cơ chế ma trận đo $R$** | Đẳng hướng cố định | Cố định | Cố định | Cố định | **Thích nghi theo trạng thái kênh & Đồng thuận** |
| **Độ mượt & Ổn định quỹ đạo** | Kém, giật cục | Trung bình | Khá | Tốt | **Rất cao (Độ lệch chuẩn RMSE chỉ 0.15 cm)** |
| **Số tham số AI & Kích thước** | 0 | 0 | ~16k params (~64 KB)| ~16k params (~64 KB)| **~16k params (~64 KB)** |
| **Khả năng chạy Realtime nhúng** | Rất cao | Rất cao | Rất cao | Rất cao (TFLite/NumPy) | **Rất cao (TFLite/NumPy trên Pi 4)** |

---

## 5. Hướng dẫn chạy code

### 5.1. Cài đặt môi trường

Yêu cầu môi trường Python 3.10+:
```bash
# Cài đặt các gói phụ thuộc cơ bản
pip install numpy pandas scipy scikit-learn tensorflow matplotlib seaborn pyserial
```

Hoặc trên thiết bị nhúng Raspberry Pi:
```bash
cd hardware/pi_runtime
pip3 install -r requirements.txt
```

---

### 5.2. Huấn luyện mô hình phân loại (Classification)

Script [`experiments/train_model.py`](experiments/train_model.py) thực hiện nạp dữ liệu CIR động từ thư mục `data/raw/`, trích xuất 57 đặc trưng và huấn luyện mạng Tiny 1D-CNN.

```bash
# Kiểm tra cấu hình dữ liệu và kiến trúc mạng (Dry-run, không ghi đè model)
PYTHONPATH=src python3 experiments/train_model.py --dry-run

# Huấn luyện mô hình Tiny CNN trên đủ 5 lớp môi trường
PYTHONPATH=src python3 experiments/train_model.py

# Huấn luyện mô hình chỉ trên 3 lớp chính (0=LOS, 1=Board, 4=Table)
PYTHONPATH=src python3 experiments/train_model.py --labels 0,1,4
```

---

### 5.3. Huấn luyện & Đánh giá bám quỹ đạo / Hiệu chỉnh bias (Evaluation Pipeline)

Script [`experiments/eval_pipeline.py`](experiments/eval_pipeline.py) thực thi toàn bộ chu trình đánh giá đồ án:
1. Đọc dữ liệu quỹ đạo Đi thẳng `315G2_forward_6163mm.csv` để tự động huấn luyện Tiny 1D-CNN hồi quy bù Range Bias (Huber Loss).
2. Tự động xuất model artifacts (`.keras`, `.tflite`, `.npz`, `scaler.pkl`) vào `outputs/checkpoints/` và `hardware/pi_runtime/models/`.
3. Đánh giá quỹ đạo trên 3 kịch bản: Quanh bàn nhỏ (Square), Quanh bàn lớn (Rectangle), và Đi cả phòng (Board Rectangle).
4. So sánh đối sánh 5 thuật toán (LSE, CNN-LSE, EKF, CNN-EKF const $R$, CNN-EKF adaptive $R$) và tính toán các chỉ số P2P / Contour RMSE.

```bash
# Chạy pipeline đánh giá hoàn chỉnh
PYTHONPATH=src python3 experiments/eval_pipeline.py
```

---

### 5.4. Chạy thời gian thực trên Raspberry Pi (`hardware/pi_runtime`)

Triển khai trực tiếp trên xe tự hành AMR kết nối cổng Serial với Tag UWB và mạch STM32:

```bash
cd hardware/pi_runtime

# 1. Chạy định vị thời gian thực CNN-EKF với ma trận thích nghi (Thuật toán đề xuất)
python3 realtime_cnnekf.py

# 2. Chạy định vị thời gian thực CNN-EKF với R cố định
python3 realtime_cnnekfconst.py

# 3. Chạy thuật toán EKF truyền thống (không có Tiny CNN)
python3 realtime_ekf.py

# 4. Chạy chế độ xe tự hành Autopilot (Bám quỹ đạo & Né vật cản động/tĩnh)
python3 autopilot_cnnekf.py
```
# uwb-agv-lpcaekf
# uwb-agv-lpcaekf
