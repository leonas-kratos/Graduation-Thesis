# Vận tốc `$IMU` và bandwidth SF-MCCUKF

Mốc hiệu chuẩn do người dùng cung cấp: xe chạy thực 146 mm/s. Log cũ
`result_SF-MCCUKF.csv` có trung vị vận tốc khi chạy khoảng 332,31 mm/s.
Hệ số hiệu chuẩn khoảng cách/vận tốc là `146 / 332.31 = 0.43934880081851285`.
Đây là hiệu chuẩn thực nghiệm tại mốc tốc độ này, không phải thông số CPR
vật lý đã đo độc lập. Không sửa hay thay thế log gốc.

## Firmware và lệnh chạy

Makefile tại `bing/` chọn `Xe/micro_ros_firmware`, nhánh `GIALONG_CONTROL=1`.
Phép đổi xung encoder dùng CPR hiệu dụng để áp dụng hiệu chuẩn một lần.
Do đó phản hồi PI tốc độ và bản tin `$IMU,<v_mm_s>,<yaw_deg>` dùng chung
vận tốc đã hiệu chuẩn. Dấu tiến/lùi được giữ nguyên. Mặc định đi thẳng
của `serial_keyboard.py` và `forPi_qvu` là `0.146 m/s`.

```bash
cd ~/uwb/uwb_robot_localization/leonas/CAR/bing
make terminal-build
# Nạp firmware đã build khi ST-Link kết nối đúng xe:
make terminal-flash

cd forPi_qvu
# Firmware đã hiệu chuẩn: scale mặc định = 1
python3 realtime_mcc.py --algo SF-MCCUKF --route
# Firmware cũ chưa nạp: hiệu chuẩn ở Pi tạm thời
python3 realtime_mcc.py --algo SF-MCCUKF --route --legacy-imu-speed
```

Pi chỉ lấy vận tốc/góc từ `$IMU`, không dùng `$TEL` để ghi đè. Không gán
cứng vận tốc 146 khi xe chạy: số đo vẫn thay đổi theo xung thực, có dấu và
về 0 khi dừng. Tốc độ thực sau nạp cần được đo lại trên xe.

`robot_v` trong CSV/raw là vận tốc đã áp dụng scale, đúng giá trị đưa vào
bộ lọc. `robot_v_raw` lưu số `$IMU` gốc; `imu_v_scale` lưu scale đã dùng.
Log mới luôn replay với scale mặc định 1. Không dùng `--legacy-imu-speed`
cho log mới vì sẽ hiệu chuẩn lần hai.

## Bandwidth tự thích nghi

SF-MCCUKF dùng chung `speed_adaptive_bandwidth` trong `mcc_events.py` cho
Python và Numba, trước mỗi cập nhật range:

```text
bw² = R_UWB + max(0, (P_xx + P_yy)/2)
      + [1.4826 × median(|innovation trước đó|)]²
      + [|v_mm_s| × thời gian từ lần đo trước của anchor]²
```

Mỗi anchor giữ tối đa 32 innovation. Khoảng thời gian được giới hạn 0,5 s
như bước dự báo hiện có. Chưa có lịch sử thì dùng R và độ bất định trạng
thái. Innovation hiện tại chỉ được thêm sau khi tính bandwidth, tránh
một outlier mới tự mở rộng kernel của nó. Vận tốc tăng làm tăng thành phần
chuyển động; tiến/lùi cùng tốc độ dùng cùng độ rộng. Lịch sử được reset
cho mỗi tracker/dataset.

Không có `SFMCC_KERN_BW` để chỉnh hoặc autotune. CSV SF-MCCUKF thêm
`sfmcc_bw_mm`; console/log offline hiển thị BW. MCCUKF không sensor fusion
vẫn dùng bandwidth riêng của thuật toán đó.

## Offline, JIT và autotune

```bash
# File cũ có robot_v ~332 mm/s:
python3 mcc_offline.py result_SF-MCCUKF.csv --algo SF-MCCUKF --headless --legacy-imu-speed --out /tmp/sfmcc_adaptive.txt
python3 jit_trackers.py result_SF-MCCUKF.csv --legacy-imu-speed
python3 autotune.py result_SF-MCCUKF.csv SF-MCCUKF --legacy-imu-speed

# File mới đã lưu robot_v hiệu chuẩn: bỏ --legacy-imu-speed.
```

Các tham số Q/R và giới hạn adaptive lambda nằm trong `mcc_config.py`.
Lưu kết quả autotune vào file chung này, không dán hai bản riêng. Autotune
không tối ưu bandwidth SF-MCCUKF; tên study chứa phiên bản `auto_bw_v1` và
scale vận tốc để không resume điểm số từ phiên bản cố định BW hoặc scale
khác. `--v-scale` cho phép một hiệu chuẩn khác, loại trừ lẫn nhau với
`--legacy-imu-speed`.
