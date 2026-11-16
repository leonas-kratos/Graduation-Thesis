# Realtime V2 dùng góc yaw

Chạy `python3 realtime_mccV2.py --algo SF-MCCUKF`. Đầu vào `$IMU` vẫn là
`v_mm_s,yaw_deg`. `--theta-sign` mặc định -1 và `--theta-offset` giữ nguyên
cách đổi hệ trục; không lấy đạo hàm góc, không tích phân yaw như gyro rate.

`realtime_v2_algorithms.py` chứa phần số học chuyển từ `mcc_offlineV2.py`:

- LSE tuyến tính có trọng số.
- SF-KF cập nhật vị trí LSE; SF-UKF cập nhật từng range trong bộ 4 range.
- SF-MCCUKF cập nhật đồng thời 4 range, kernel BW cố định và adaptive lambda.
- MCCUKF thuần UWB dùng `[x,y,vx,vy]`, không sử dụng IMU.
- Các bộ lọc trên khởi tạo từ 5 nghiệm LSE. Mỗi lượt đủ 4 anchor mới chạy
  một bước dự báo/cập nhật, dùng thời gian giữa hai lượt.

Ba bộ SF giữ trạng thái nguồn `[x,y,v,omega,theta]`. Khác biệt có chủ đích:
đo yaw cập nhật trực tiếp theta; omega là trạng thái ẩn. `R_IMU_THETA` lấy
cùng giá trị số của `R_IMU_OMG` trong nguồn, nhưng nay có đơn vị rad².
Sai số đo yaw được wrap về [-pi,pi). Heading khởi tạo từ góc nhận được.

Các tham số nằm trực tiếp trong `realtime_mccV2.py`. Chiều cao mặc định là
1400 mm theo offline V2; có thể chọn `--height`. Tọa độ/ID anchor vẫn đọc
từ `setup.txt` thực tế, không chép đè cách đánh số khác trong offline V2.

GUKF không có trong offline V2 nên giữ nguyên bản GUKF hiện có. LSE,
MCCUKF và GUKF không hợp nhất góc hay tốc độ góc. Các bản V1, offline,
JIT và tuning được giữ nguyên.
