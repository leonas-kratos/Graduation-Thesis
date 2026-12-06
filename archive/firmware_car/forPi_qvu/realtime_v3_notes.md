# Realtime V3

Chạy `python3 realtime_mccV3.py --algo SF-MCCUKF`. Kết quả mặc định:
`result_SF-MCCUKF_V3.csv`. V1, V2, offline, firmware và tuning không sửa.
Đầu vào vẫn là vận tốc mm/s và góc yaw độ, với `--theta-sign`,
`--theta-offset`, `--v-scale` như bản realtime trước.

## SF-MCCUKF và MCCUKF

- Kernel bandwidth cố định, không adaptive theo vận tốc.
- Trọng số MCC tính một lần từ innovation trước cập nhật. Không dùng
  residual sau cập nhật để làm phép đo ngoại lai có vẻ phù hợp hơn.
- Nếu trọng số chạm sàn 1e-4, bỏ cập nhật range đó. Ngoại lai này không
  cập nhật thống kê innovation, lambda hoặc covariance.
- Giữ trung bình mũ innovation bình phương riêng từng anchor, chỉ từ các
  mẫu có trọng số >0,1. Trung bình dùng 0,9 giá trị trước và 0,1 mẫu mới.
- Lambda được tính trước hiệu chỉnh và áp dụng ngay trên covariance
  dự báo hiện tại: `P <- lambda * P`. Q không bị nhân lambda.
- Công thức ghép phương sai là:
  `lambda = clip((E[innovation²] - R/weight) / spread, LAM_MIN, LAM_MAX)`.
  `spread` là phương sai range dự báo từ covariance trước khi inflation.
  Sau inflation, tính lại sigma points và các moment range. Đây là phép
  ghép phương sai xấp xỉ trong mô hình range phi tuyến, không đảm bảo
  covariance thống kê chính xác khi có bias cảm biến chưa được mô hình hóa.
- Giới hạn mới: SF-MCCUKF [1,20], MCCUKF [1,20.3877]. Giá trị dưới 1 không
  dùng cho cơ chế fading tăng covariance này. Không có spread thì dùng 1.
- MCCUKF chuyển sang `[x,y,vx,vy]`, mô hình vận tốc không đổi, không dùng
  IMU. Bỏ trung bình 3 range quá khứ vốn tạo trễ khi xe chạy.

## Các bộ lọc khác và xử lý chung

- Khởi tạo vị trí bằng LSE khi đủ 4 anchor lần đầu; trước đó xuất NaN,
  không xuất tâm phòng. Bộ SF khởi tạo vận tốc và heading từ mẫu IMU có sẵn.
- SF-KF giữ mô hình EKF, cập nhật IMU dùng dạng Joseph cho covariance.
- SF-UKF/SF-MCCUKF xử lý heading trên không gian góc, wrap innovation
  qua ±180°. Covariance được đối xứng và sửa các eigenvalue không dương
  trước khi lấy Cholesky.
- Q có mốc thời gian 0,05 s: `Q_dt=Q*dt/0.05`. Timestamp trùng không thêm
  process noise. dt giữ giới hạn 0..0,5 s như bản trước.
- Khi chạy live, timestamp của RobotReader dùng để chỉ hợp nhất mỗi mẫu
  IMU một lần; không coi cùng một mẫu IMU là nhiều phép đo độc lập theo
  số bản tin anchor. API replay không truyền timestamp IMU sẽ coi mỗi
  sự kiện có một mẫu IMU mới.
- GUKF giữ smoothing Gaussian nhân quả nhưng bù chuyển động: range quá
  khứ được dịch tới thời điểm hiện tại bằng vận tốc ước lượng. Đây là
  xấp xỉ chống trễ; không coi các mẫu đã làm trơn là độc lập để giảm R.
- LSE giữ cách giải và nhịp đủ lượt anchor của bản realtime trước.

CSV thêm `innovation_mm`, `mcc_weight`, `fading_lambda` để kiểm tra hành vi
thực tế. Đơn vị R_UWB là mm²; R_IMU_V là (mm/s)²; R_IMU_THETA là rad².

## Tham số và kiểm tra

Q/R/BW ban đầu được sao chép từ realtime V1 tại thời điểm tạo V3; riêng
lambda thay ý nghĩa và giới hạn như trên, MCC thêm `MCC_Q_VXY=0.5`.
Do Q nay theo thời gian và cơ chế fading đã đổi, bộ tuning cũ không được
coi là tối ưu cho V3. Không chạy tuning trong lần sửa này.

Các kiểm thử giả lập kiểm tra lambda theo sai lệch trước cập nhật, ngoại
lai lớn, giới hạn Gaussian so với UKF, covariance, góc wrap, timestamp
trùng, chống cập nhật IMU lặp và bù trễ GUKF. Chưa có log ground truth hợp
lệ để xác nhận RMSE V3 tốt hơn LSE; CSV đang sai không dùng làm bằng chứng.
