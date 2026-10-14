# TỔNG QUAN LÝ THUYẾT ĐỊNH VỊ FGO-EKF KẾT HỢP HỌC SÂU 1D-CNN

Tài liệu này tổng hợp đầy đủ cơ sở toán học, mô hình trạng thái, kiến trúc mạng Tiny 1D-CNN, đồ thị nhân tố và quy trình tích hợp (pipeline) tạo nên thuật toán **FGO-EKF** dùng trong định vị UWB trong nhà khi có vật cản NLOS.

---

## 1. MỤC LỤC TÀI LIỆU LÝ THUYẾT (THƯ MỤC `Theory/`)

1. [01_EKF_Formulation.md](01_EKF_Formulation.md): Mô hình trạng thái động học, các phương trình mở rộng của Extended Kalman Filter (EKF) chuẩn và Sensor Fusion với Odometry/IMU.
2. [02_Tiny_1D_CNN_Architecture.md](02_Tiny_1D_CNN_Architecture.md): Kiến trúc mạng nơ-ron tích chập 1D (Tiny 1D-CNN đa nhiệm & hồi quy thuần), vector đặc trưng 57 chiều (CIR + PHY), hàm mất mát Huber loss và lượng hóa INT8.
3. [03_FGO_Formulation.md](03_FGO_Formulation.md): Tối ưu hóa đồ thị nhân tố (Factor Graph Optimization - FGO), các loại nhân tố (Prior, Odometry, Ranging, GDOP/NIS Gating), tuyến tính hóa và thuật toán giải lặp Gauss-Newton trên cửa sổ trượt.
4. [04_FGO_EKF_Fusion_Pipeline.md](04_FGO_EKF_Fusion_Pipeline.md): Quy trình kết hợp tổng thể FGO-EKF, cơ chế hai tầng (EKF Prior generation + FGO Sliding Window smoothing + State feedback), sơ đồ luồng dữ liệu (Data Pipeline).
5. [05_KalmanNet_Architecture.md](05_KalmanNet_Architecture.md): Lý thuyết và kiến trúc mạng GRU-KalmanNet (Revach et al., IEEE TSP 2022) với hai nhánh GRU 64 chiều học trực tiếp ma trận Kalman Gain.
6. [FGO_EKF_Theory_Document.pdf](FGO_EKF_Theory_Document.pdf): Tài liệu báo cáo lý thuyết dạng LaTeX PDF (16 trang), đầy đủ sơ đồ khối TikZ của FGO-EKF, kiến trúc KalmanNet, bảng so sánh và 12 đồ thị Trajectory/CDF.

---

## 2. TÓM TẮT CÁC PHƯƠNG TRÌNH TOÁN CỐT LÕI

### 2.1. Extended Kalman Filter (EKF)

- **Vector trạng thái:** $\mathbf{x}_k = [x_k, y_k]^T \in \mathbb{R}^2$ (m)
- **Vector điều khiển odometry:** $\mathbf{u}_k = [v_k, \theta_k]^T$ (vận tốc dài m/s và góc hướng rad)
- **Phương trình dự báo (Prediction):**
  $$\mathbf{x}_{k|k-1} = \mathbf{x}_{k-1|k-1} + \begin{bmatrix} v_k \cos(-\theta_k) \Delta t \\ v_k \sin(-\theta_k) \Delta t \end{bmatrix}$$
  $$\mathbf{P}_{k|k-1} = \mathbf{P}_{k-1|k-1} + \mathbf{Q}_k, \quad \mathbf{Q}_k = \mathbf{Q}_{\text{base}} \left(1 + \left(\frac{v_k}{0{,}1}\right)^2\right)$$
- **Phương trình đo khoảng cách UWB tới Anchor $i$ tại $\mathbf{p}_i = [x_{a,i}, y_{a,i}]^T$:**
  $$h_i(\mathbf{x}_k) = \|\mathbf{x}_k - \mathbf{p}_i\|_2 = \sqrt{(x_k - x_{a,i})^2 + (y_k - y_{a,i})^2}$$
  $$\mathbf{H}_{i,k} = \nabla_{\mathbf{x}} h_i(\mathbf{x}_k) = \frac{\mathbf{x}_{k|k-1} - \mathbf{p}_i}{\|\mathbf{x}_{k|k-1} - \mathbf{p}_i\|_2} \in \mathbb{R}^{1 \times 2}$$
- **Phương trình cập nhật (Update):**
  $$y_{i,k} = \tilde{z}_{i,k} - h_i(\mathbf{x}_{k|k-1})$$
  $$S_{i,k} = \mathbf{H}_{i,k} \mathbf{P}_{k|k-1} \mathbf{H}_{i,k}^T + R_{i,k}$$
  $$\mathbf{K}_{i,k} = \mathbf{P}_{k|k-1} \mathbf{H}_{i,k}^T S_{i,k}^{-1}$$
  $$\mathbf{x}_{k|k} = \mathbf{x}_{k|k-1} + \mathbf{K}_{i,k} y_{i,k}$$
  $$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_{i,k} \mathbf{H}_{i,k}) \mathbf{P}_{k|k-1}$$

---

### 2.2. Tiny 1D-CNN Range Bias & Channel Classification

- **Đặc trưng đầu vào 57 chiều:**
  $$\mathbf{f} = [\text{CIR}_0, \dots, \text{CIR}_{49}, \text{CIR\_PWR}, \text{FP\_AMP1}, \text{FP\_AMP2}, \text{FP\_AMP3}, \text{STDEV\_NOISE}, \text{MAX\_NOISE}, r_{\text{raw}}]^T$$
- **Ước lượng sai lệch cự ly (Range Bias):** $\hat{b}_i = \text{CNN}_{\text{bias}}(\mathbf{f}_i)$ (m)
- **Cự ly sau khi bù bias:**
  $$\tilde{z}_{i,k} = \max(0{,}01, z_{i,k} - \hat{b}_{i,k})$$
- **Hàm mất mát Huber Loss:**
  $$L_\delta(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{khi } |y - \hat{y}| \le \delta \\ \delta |y - \hat{y}| - \frac{1}{2}\delta^2 & \text{ngược lại} \end{cases}$$
  với $\delta = 0{,}05\text{ m}$.

---

### 2.3. Tối ưu hóa Đồ thị Nhân tố (Factor Graph Optimization - FGO)

- **Vector biến tối ưu toàn bộ cửa sổ trượt $W$ bước:**
  $$\mathcal{X} = [\mathbf{x}_0^T, \mathbf{x}_1^T, \dots, \mathbf{x}_{W-1}^T]^T \in \mathbb{R}^{2W}$$
- **Hàm mục tiêu phi tuyến bình phương tối thiểu:**
  $$\mathcal{X}^* = \arg\min_{\mathcal{X}} \left\{ \sum_{k=0}^{W-1} \|\mathbf{x}_k - \mathbf{x}_{k}^{\text{prior}}\|_{\mathbf{\Omega}_{\text{prior}}}^2 + \sum_{k=0}^{W-2} \|\mathbf{x}_{k+1} - (\mathbf{x}_k + \Delta \mathbf{u}_k)\|_{\mathbf{Q}_k^{-1}}^2 + \sum_{k=0}^{W-1} \sum_{i=1}^{M} \|\tilde{z}_{i,k} - \|\mathbf{x}_k - \mathbf{p}_i\|\|_{R_{i,k}^{-1}}^2 \right\}$$
- **Hiệu chỉnh ma trận hiệp phương sai đo lường thích nghi:**
  $$R_{i,k} = R_{\text{base}} \cdot \frac{1}{\max(0.05, p_{\text{LOS},i,k})} \cdot \text{GDOP}_k^2 \cdot \frac{1}{\max(0.02, w_{\text{NIS},i,k})}$$
  Trong đó GDOP:
  $$\text{GDOP}_k = \sqrt{\text{tr}\left((\mathbf{H}_k^T \mathbf{H}_k)^{-1}\right)}$$
- **Bước giải lặp Gauss-Newton:**
  $$\mathbf{J}^T \mathbf{\Omega} \mathbf{J} \, \Delta \mathcal{X} = -\mathbf{J}^T \mathbf{\Omega} \mathbf{r}(\mathcal{X})$$
  $$\mathcal{X}^{(l+1)} = \mathcal{X}^{(l)} + \Delta \mathcal{X}$$

---

### 2.4. Cơ chế tích hợp Hybrid FGO-EKF

1. **Giai đoạn khởi tạo & bước trượt cục bộ:** EKF chạy bộ lọc dự báo để cấp nghiệm ban đầu ($\mathbf{x}_k^{\text{prior}}$) đáng tin cậy.
2. **Giai đoạn tối ưu chuỗi:** Khi bộ đệm đạt cửa sổ $W$, FGO giải đồng thời toàn bộ quỹ đạo trong cửa sổ, triệt tiêu sai số phi tuyến tính cục bộ của phép tuyến tính hóa từng bước đơn lẻ của EKF.
3. **Phản hồi trạng thái (Feedback loop):** Tọa độ $\mathbf{x}_{W-1}^*$ từ FGO được cập nhật ngược lại làm trạng thái hiện thời của robot cho các chu kỳ đo tiếp theo.
