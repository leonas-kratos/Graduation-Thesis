# Bàn giao dự án xe cho AI tiếp theo

Cập nhật: 06/10/2026. Tài liệu ghi trạng thái cuối phiên làm việc; hãy kiểm tra
lại thiết bị và tiến trình đang chạy trước khi thao tác phần cứng.

## 1. Trạng thái hiện tại đã kiểm tra ngày 06/10/2026

**Cập nhật giữ vùng cũ và xóa vật cản ở ô tia đi xuyên:**
OccupancyGrid now separates committed free-state history (`known_free`
bytearray) from pending consecutive hit confirmation (`pending_hits`).
- Each observed free cell without a same-scan endpoint is set free at once
  (odds=-30, known_free=1) and removed from occupied landmarks.
- Confirmed occupied hit remains occupied; unknown candidates need two
  consecutive scan returns; previously free cells need three consecutive
  returns. Pending hits never repaint committed free cells to unknown.
- Unobserved cells retain identical committed evidence/color/world position;
  no time decay, deletion outside range or reprojecting old raster. Pending
  counters may expire if not observed but cannot change map color.
- Map expansion copies free flags and remaps pending/occupied indices using
  the same integer world-cell offsets as the evidence raster; clear resets
  all new state. Published odds/free arrays are copied before writes.
- Viewer revision digest now includes occupancy_grid.py, so printed revision
  changes with this map policy as well. Restart make terminal-web/open new
  URL to load it. No firmware/motion change, no automated or live tests run;
  Python syntax compiled. Artifact build/gialong/map_free_history_update.json.

**Ảnh lệch tâm và chống dùng trang cũ (17:xx):** đã tải/xem ảnh user tại
https://kommodo.ai/i/gvogQd7tp3aUPuXOobYO; bản gốc lưu
/tmp/xe-lidar-center-evidence.png. Ảnh cho thấy arrow gần giữa canvas còn
free-ray fan hội tụ dưới/trái; không có cyan scan/ruler của source mới.
User xác nhận đúng cwd root. Attempted live HTTP read (read-only) but
127.0.0.1:8765 refused connection, so running version could not be proven.
Old source in /tmp/xe-straight-map-before/lidar_view.html uses cx0/cy0
center for robot while raster now has asymmetrically expanded world bounds;
this explains that old rendering's offset. Current root source already
projects using world bounds and shared scan_pose. Do not claim current
physical display was verified or assert caching is proven.
Added source-content view_revision (Python + HTML), matching API/page tokens,
unique session/revision query in printed URL, query-aware HTTP routing, and
no-cache headers. New browser code reloads on a newer server revision and
asks restart if old backend does not provide view_revision. User should
restart make terminal-web and open the NEW full printed URL. Existing old
browser JS cannot auto-reload until the new page is opened once. Firmware
unchanged. Python/JS syntax compiled; no motion or automated tests run.

**Cập nhật tâm LiDAR/mũi tên:** người dùng báo tâm vùng quét lệch mũi tên,
yêu cầu mũi tên là xe và là tâm LiDAR (extrinsic translation = 0).
`ViewerState` now atomically publishes mapped_scan, scan_world, scan_pose,
scan_frame/time together with map_pose and grid after registration. API scan
uses the deskewed local scan from that same completed frame, rather than a
new raw scan paired with an older registered pose. Stale mapped frames are
hidden. Browser draws live cyan returns/rays from scan_pose; robot uses the
same currentVehiclePose and projection, so origin is the yellow center dot.
Stored red map evidence is never shifted/recentered. Both panels use the
same vehicle pose. Python/JS syntax compiled; no behavior/motion tests run.
Attempted read-only live API inspection, but port 8765 was not running.
Requested optional screenshot; no image available during implementation.
Restart make terminal-web and reload browser. No firmware change/flash in
this update. Artifact: build/gialong/lidar_center_update.json.

**Trạng thái mới nhất — bù lệch trái khi tiến và map thế giới mở rộng:**
Người dùng yêu cầu sửa/nạp, họ tự thử; không gửi lệnh chạy trong lần này.
- `motor_output.c` thêm PI riêng từng bánh chỉ cho đi thẳng: P=18, I=16,
  lọc tốc độ encoder 80 ms, integral ±8 PWM, tổng correction ±12 PWM.
  `GialongMotor_UpdateStraightFeedback(vl,vr,dt,enabled)` bật khi mask=3,
  lệnh thẳng hợp lệ; reset STOP/timeout/quay/cua, integral từng bánh reset
  khi đổi chiều. Motor/yaw/encoder signs và tốc độ đặt .36/15 RPM giữ nguyên.
- Heading/yaw tích hợp gyro đã trừ stationary bias; yaw đứng yên khi
  STOP/timeout và hai bánh không di chuyển. Bias vẫn được học lúc đứng yên.
- `telemetry_event` now publishes measured TEL velocities as left/right;
  target_left/right retained separately. SerialVehicle stamps TEL with
  current STATE uptime; publish only matched uptime samples. PathEstimator
  uses uptime dt, discards stationary IMU drift and unwraps yaw locally.
- OccupancyGrid(auto_expand=True) for ViewerState only. 4 cm resolution,
  grows in 64-cell chunks; maintains old cell evidence/world positions and
  publishes explicit bounds. North-up storage retained (ROS default fixed
  grid remains; do not assume its north-up raster is standard ROS XY order).
  Integer grid offsets preserve cell identity across growth. One odds update
  per cell per scan; hit priority; hit +35/free -6; clamp -30..100; red/landmark
  threshold 50 (at least two hits). Unobserved old cells do not decay.
- ScanMatcher.match_map anchors the current scan to confirmed world cells
  near the predicted pose, with overlap/error/improvement gates. Startup
  uses scan-to-scan only before 30 landmarks; weak geometry falls back to
  actual odometry. No loop closure/global SLAM. Mapping pauses on stale
  vehicle telemetry. Heavy grid/matching work does not hold vehicle lock.
- Browser projects both map/path using world extents, uniform scale, meters
  ruler, grow-only path bounds and measured travel distance. Restart
  make terminal-web and reload the page; in-memory old maps are not migrated.
- Firmware compiled; Python and JS syntax compiled. Existing test fixtures
  adjusted to updated interfaces/obstacle confirmation/stationary yaw, but
  NO tests were added or run; no visual/physical claim of drift elimination.
  User will evaluate. Source hashes refreshed; artifact records flash and
  verification scope in build/gialong/straight_map_update.json.
- GitNexus tools/index unavailable; direct call paths reviewed manually.
  Pre-change source copies: /tmp/xe-straight-map-before.

**Lịch sử trước lần bù đi thẳng/map — quay 15 RPM và giảm giật:** host/firmware đặt riêng
15 RPM/bánh (~0,0534 m/s; UART angular ±0,610 rad/s), giữ đi 0,36 m/s
và toàn bộ dấu/phím đã được xác nhận. `motor_output.c` giới hạn tăng PWM
250 điểm phần trăm/s và giảm 400 điểm/s chỉ khi quay; nghỉ 80 ms trước
khi đảo cực. Trạng thái ramp theo dõi cả output đi thẳng/STOP để chuyển
chế độ đúng. Gyro nhánh quay lọc thời gian 80 ms. STOP/watchdog và cắt
quá tốc vẫn cắt ngay. Đã build/nạp Verified OK; hai kiểm tra C, 10 kiểm
tra host Python và hai kiểm tra manifest đều qua. Chỉ thử quay trái/phải
0,9 s mỗi chiều, rồi thử đổi trái→phải trực tiếp; fault=0, encoder cả hai
bánh có xung đúng dấu, yaw đúng chiều, cuối cùng target/vận tốc đo về 0
và STOP xác nhận. Chưa có người dùng xác nhận cảm giác mượt sau thay đổi.
Log/hash: `build/gialong/turn15_smooth_verification.json`. Các ghi chú
10/8 RPM phía dưới là lịch sử. GitNexus không khả dụng trong phiên;
đã đọc thủ công đường gọi controller → output → driver trước khi sửa.

**Lịch sử 10 RPM:** người dùng tăng quay từ 8 lên 10 RPM và yêu cầu chỉ
thử quay, làm nhanh. Host/firmware đã đặt 10 RPM (~0,0356 m/s/bánh,
angular ±0,407 rad/s), giữ nguyên tiến/lùi 0,36 và toàn bộ dấu/phím đã
xác nhận. Đã nạp Verified OK; chỉ thử quay trái/phải mỗi chiều 0,5 s,
fault=0, yaw đúng dấu, encoder có xung cả hai bánh, STOP xác nhận.
Log/hash mới: `build/gialong/turn10_verification.json`.

**Cấu hình mới nhất — thay thế các dấu ở các bản trước:** người dùng báo
↑/↓ thực tế ngược sau khi sửa ←/→. Đã thống nhất quy ước ở tầng motor:
`MOTOR_DIRECTION=-1` cho vận tốc/PWM; host ↑ linear dương, ↓ âm, ← angular
dương, → âm. Đồng thời encoder trái/phải +1, gyro yaw +1 để đo theo cùng
quy ước. Hai phím xoay vẫn tạo đúng chiều điện như bản trước, còn tiến/lùi
đảo lại theo phản hồi của người dùng. Tiến/lùi đặt 0,36 m/s; quay đặt riêng
8 RPM/bánh (~0,0285 m/s, thân xe ~0,3255 rad/s). Motor minimum vẫn 4 RPM,
PWM quay base/max 56/68%, UART nhận ±0,36.

Đã build/nạp `Verified OK`, 47 kiểm tra Python và 4 chương trình C qua.
Đã thử cả ↑/↓/←/→ bằng KeyDecoder thật và SerialVehicle.send: fault=0,
mode=1/2/3/4, encoder đúng dấu target, yaw trái tăng/phải giảm. Sau mỗi
lần thử dừng 1 s, cuối cùng target/vận tốc đo hai bánh 0, STOP xác nhận.
Người dùng đã quan sát bốn lần thử và xác nhận: cả bốn hướng đã đúng theo
đầu xe. Đây là xác nhận chuyển động thực tế, ngoài bằng chứng UART/encoder/IMU.
Log/hash mới: `build/gialong/four_arrows_verification.json`.
Các đoạn tiếp theo là lịch sử; ưu tiên cấu hình này và README hiện tại.

**Cập nhật hướng và tốc độ quay:** người dùng quan sát ← quay phải và →
quay trái. Đã đảo dấu angular tại `encode_command`: ← âm, → dương.
Host `TURN_TARGET_RPM` và firmware `ROTATION_SPEED_SCALE` tăng riêng mục
tiêu quay 10%, từ 4 lên 4,4 RPM (~0,016 m/s/bánh, angular ±0,179 rad/s).
Giữ motor minimum 4 RPM, PWM base/max 56/68%, tiến/lùi 0,36 m/s, encoder
và IMU như cũ. Đã build/nạp lại, OpenOCD `Verified OK`. Kỳ vọng các kiểm
tra sẵn có đã cập nhật; chưa chạy lại bộ kiểm tra tự động.
Thử lệnh bằng chính `encode_command(3/4, DEFAULT_DRIVE_SPEED)`, mỗi chiều
0,9 s: fault=0, target hai bánh ±0,016 m/s, chiều hai bánh đã đảo so với
phím trước đây. Yaw đo trung bình độ lớn 13,78°/s và 16,09°/s trong lần thử
ngắn, gồm quá độ và trôi cảm biến. Mức tăng 10% là mục tiêu điều khiển;
không phải cam kết vận tốc đo tăng đúng 10%. Sau thử target/tốc độ đo hai
bánh về 0, STOP xác nhận. Log/hash: `build/gialong/turn44_verification.json`.

**Thay đổi sau lần kiểm tra phần cứng dưới đây:** người dùng chọn tăng riêng
phím tiến/lùi lên 0,36 m/s (×3), giữ tốc độ xoay. `serial_keyboard.py` dùng
`DEFAULT_DRIVE_SPEED = 0.36` cho CLI và `send`, giới hạn tốc độ 0,10–0,36.
Ban đầu chỉ đổi terminal nên firmware từ chối mức 0,36 vì UART giới hạn
0,35 m/s, xe không tiến/lùi. Đã sửa `SERIAL_MAX_LINEAR_SPEED = 0.36` trong
`Standalone/serial_control/protocol.h`, dùng chung cho parser và bản drive
serial cũ; build/nạp lại `Verified OK`. `make terminal-web` dùng mặc định
này khi mở lại. Nhánh quay và thuật toán gialong không đổi. Đã thử mỗi
chiều 0,35 s ở lệnh 0,36 m/s: fault=0, mode=1/2, target trung bình ±0,36,
xung dương/âm ở cả hai bánh. STOP được xác nhận cuối phép thử; encoder còn
ghi quán tính trong 0,25 s đầu sau dừng. Log và hash binary mới ở
`build/gialong/speed036_verification.json`.
Đã cập nhật kỳ vọng các kiểm tra CLI/parser có sẵn, chưa chạy lại bộ kiểm
tra tự động trong lần sửa này.
Các số đo phần cứng và kết quả kiểm tra 0,12 m/s dưới đây thuộc bản trước.

Yêu cầu của lần sửa firmware trước: sửa encoder trái, tiến xung dương/lùi xung âm, giảm tốc
quay và giữ tốc độ đi **đặt 0,12 m/s**. Đã sửa, build và nạp qua ST-Link;
OpenOCD báo `Verified OK`. Không dùng hệ số ×3. Hai encoder đều đọc được.

- Encoder trái thực tế tại J8, PA6/PA7 (sơ đồ STUDY_KIT), dùng EXTI quadrature
  vì TIM3 đang phát PWM motor. Có thêm đầu dự phòng J7/TIM5 và J9/TIM4;
  tự chọn theo xung trái, không thay bằng xung phải. Log id trái = 2 trên xe.
- Encoder phải PC6/PC7 TIM8. Hai chiều bộ đếm thô đều nhân -1; đã kiểm tra
  lệnh tiến có xung dương hai bánh, lùi có xung âm hai bánh.
- IMU lắp trên xe có dấu gyro thô ngược yaw theo hai bánh. Controller nhân -1;
  sửa bù hướng cả tiến/lùi, giới hạn bù để không đảo chiều một bánh khi đi
  thẳng. Tốc độ đặt trung bình vẫn 0,12 m/s; feedforward motor giữ nguyên.
- Quay: mục tiêu 4 RPM/bánh (~0,014 m/s, thân xe ~9,3°/s). PWM phản hồi gyro,
  base 56%, giới hạn 68%, P=70/I=20. PWM 35% đã thử nhưng không thắng ma sát.
  Khi thiếu IMU dùng PWM 18%, có thể không quay được. Không tăng tốc đi.
- Thử cuối trên xe: tiến/lùi mỗi chiều 0,6 s có dấu xung đúng hai bánh, yaw
  lệch +0,16°/-0,15°; quay mỗi chiều 0,9 s đo trung bình +12,15°/s/-11,65°/s.
  Số đo gồm quá độ khởi động và trôi IMU, không bảo đảm cho mọi pin/mặt sàn.
  Người dùng chưa quan sát trực tiếp bánh quay; bằng chứng là encoder/IMU.
- Sau thử: STOP được xác nhận, target và vận tốc đo hai bánh về 0.
- 47 kiểm tra Python và 3 chương trình kiểm tra C (controller, motor output,
  encoder) đều qua. Build dùng đúng `Standalone/gialong_control`.
- Encoder/IMU log liên tục cả khi điều khiển, mỗi loại một dòng CRLF. Điều
  khiển log khi bấm. `$STATE,BING_SERIAL,2` là định dạng telemetry, không phải
  phiên bản firmware; `$ENC` có delta xung cả hai bánh và id đầu trái.
- GitNexus không có tool/index/CLI trong phiên này; đã rà caller thủ công.

Chạy từ thư mục firmware:

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
make terminal-web
```

Đã nạp bản hiện tại; `terminal-web` không tự nạp lại. Nếu đổi mã nguồn,
`make terminal-flash` build/nạp qua ST-Link. Xem cấu hình và wiring tại
`Standalone/gialong_control/README.md`, hash nguồn tại `source_manifest.json`,
log phần cứng/hash binary tại `build/gialong/encoder_turn_verification.json`.

## Ghi chép lịch sử

Các mục 2 trở đi dưới đây là lịch sử các phiên trước, có cấu hình đã thay thế
(nhân ×3, dấu motor, cổng encoder, tốc độ quay, trạng thái chưa nạp). Khi có
mâu thuẫn, dùng mục 1 và README hiện tại, không khôi phục cấu hình lịch sử.

## 2. Vị trí dự án và nguồn thuật toán

Workspace:

```text
/home/gialong-pi/uwb/uwb_robot_localization/bing
```

Firmware làm việc:

```text
/home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
```

Nguồn người dùng chỉ định:

```text
/home/gialong-pi/uwb/uwb_robot_localization/gialong/micro_ros_firmware/micro_ros_stm32cubemx_utils
```

Thư mục `micro_ros_stm32cubemx_utils` chỉ chứa thư viện và ví dụ micro-ROS,
không chứa thuật toán điều khiển xe. Thuật toán thực tế nằm trong folder cha:

```text
/home/gialong-pi/uwb/uwb_robot_localization/gialong/micro_ros_firmware/Core/Src/project/ros/diff_drive_node.c
```

Hàm nguồn: `Ros_DiffDriveNode_StepControl`. Không sửa repository nguồn gialong.
Bản sao đang dùng nằm trong [Standalone/gialong_control](Xe/micro_ros_firmware/Standalone/gialong_control/README.md).

## 3. Chạy, build và nạp

Chạy từ workspace `bing`:

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing
make terminal
```

Nếu cần chọn cổng:

```bash
make terminal PORT=/dev/ttyUSB1
```

Các lệnh riêng:

```bash
make terminal-build
make terminal-flash
```

`terminal-build` chỉ biên dịch. `terminal-flash` biên dịch rồi nạp và reset
STM32 bằng ST-Link/OpenOCD. Không cần nạp lại mỗi lần mở terminal.
Makefile ở `bing` chuyển các lệnh này vào `Xe/micro_ros_firmware` và truyền
biến `PORT` qua recursive make. Các lệnh cũng chạy được ngay trong folder
firmware.

| Phím | Hành động |
| --- | --- |
| ↑ | Tiến |
| ↓ | Lùi |
| ← | Quay trái tại chỗ |
| → | Quay phải tại chỗ |
| Space | Dừng |
| Q / Ctrl+C | Dừng và thoát |

Lệnh tiến/lùi mặc định 0,12 m/s và dùng trực tiếp, không nhân ×3. Lệnh quay
mặc định hiện là 0,3 rad/s; controller vẫn có sàn tốc độ quay tại chỗ 0,20 m/s
mỗi bánh. Adapter đảo dấu cả hai motor; không đổi mapping phím ở máy tính.
Giới hạn driver 265 RPM vẫn giữ (khoảng 0,944 m/s mỗi bánh). Terminal không có
sự kiện nhả phím nên dùng thời hạn phím khoảng 0,65 giây. Khi mất lệnh UART,
firmware dừng theo điều kiện gốc **tuổi lệnh >500 ms**. Chương trình gửi lệnh
20 Hz và dừng/thoát khi phản hồi quá cũ hoặc phát hiện xe reset.

Qua SSH cần terminal tương tác, ví dụ `ssh -t`. Máy đã có Python 3, pyserial,
arm-none-eabi-gcc và OpenOCD.

Kiểm tra nhận diện xe và gửi STOP, không gửi lệnh chạy:

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
python3 serial_keyboard.py --check
```

## 4. Những file đang thực sự chạy

Các đường dẫn dưới đây tính từ folder firmware:

| File / thư mục | Vai trò |
| --- | --- |
| `Standalone/gialong_control/Src/control.c` | Thân hàm điều khiển gialong chép nguyên; tên mới `GialongControl_Step` |
| `Standalone/gialong_control/main.c` | Khởi tạo HAL/RTOS, UART DMA, tác vụ điều khiển, telemetry, watchdog |
| `Standalone/gialong_control/Src/project/` | Driver motor, encoder, IMU, pin, ICM20948 từ nguồn gialong |
| `Standalone/gialong_control/Inc/` | Header nguồn và kiểu `Vector3` cục bộ |
| `Standalone/gialong_control/Src/motor_output.c` | Adapter đang dùng: giữ vận tốc controller, giới hạn theo driver rồi đảo dấu đầu ra motor |
| `Standalone/gialong_control/Src/motor_observer.c` | Adapter cũ truyền nguyên tham số, hiện bị loại khỏi build gialong |
| `Standalone/gialong_control/source_manifest.json` | Nguồn, SHA256 và các thay đổi tối thiểu của bản sao |
| `Standalone/serial_control/protocol.c` | Parser UART dùng chung; không chọn bộ điều khiển leonas |
| `serial_keyboard.py` | Nhận phím, nhận diện cổng xe, gửi lệnh, xác nhận dừng |
| `terminal_teleop.py` | Cung cấp bộ giải mã phím/lease dùng chung; còn giữ chương trình ST-Link cũ |
| `Makefile`, `firmware.mk` | Chọn nguồn build và nạp |

Lệnh build hiện chọn:

```bash
make -f firmware.mk firmware GIALONG_CONTROL=1 BUILD_DIR=build/gialong TARGET=gialong_firmware
```

Artifact đang dùng: `build/gialong/gialong_firmware.elf`, `.bin`, `.hex`, `.map`.
Mode này loại nguồn ROS, include ROS, thư viện `libmicroros` và bước kiểm tra
thư viện ROS. File/thư viện ROS vẫn có trong cây dự án để giữ bản cũ; sự hiện
diện đó không có nghĩa bản firmware hiện tại đang chạy ROS.

**Chú ý chọn đúng target:** `make build` / `make flash-firmware` trong folder
firmware vẫn thuộc luồng cũ. `firmware.mk` mặc định `DRIVE_5CM=1`, có thể chọn
bản tự đi 5 cm sau boot/reset. Với yêu cầu điều khiển hiện tại, dùng các lệnh
`terminal-*` ở trên.

## 5. Độ nguyên vẹn của thuật toán gialong

Thân hàm điều khiển được giữ nguyên từng dòng, chỉ đổi tên hàm và nối cache
lệnh với UART thay cho callback ROS. Các tham số gốc:

- PID giữ hướng IMU: Kp=1,80; Ki=0,40; Kd=0,08.
- Giới hạn tích phân ±0,3; giới hạn hiệu chỉnh bánh cố định ±0,18 m/s.
- Giữ nguyên cả nhánh tiến và nhánh lùi.
- Quay tại chỗ dùng hai bánh ngược chiều, tốc độ bánh tối thiểu 0,20 m/s.
- Đi cong: `v_left = v - omega*B/2`, `v_right = v + omega*B/2`.
- Mất lệnh hơn 500 ms hoặc lệnh dừng thì đặt PWM hai bên về 0.

SHA256 thân hàm gốc đã ghi trong manifest:

```text
d9aff14f17ad8d43f9e770d8508a72767e40c71f36b6e74864e8f91e35f91b06
```

11 file driver/header được chép từ gialong. Thay đổi ở IMU chỉ là thay kiểu
ROS `geometry_msgs__msg__Vector3` bằng `Vector3` gồm ba `double`, cùng include
tương ứng. Adapter đang dùng là `motor_output.c`: giới hạn vận tốc controller
về ±265 RPM, ghi target theo chiều mong muốn rồi đảo dấu khi gọi driver.
Adapter cũ `motor_observer.c` chỉ quan sát còn được giữ để đối chiếu, không
được liên kết cùng adapter mới. Terminal truyền trực tiếp lệnh vận tốc.

Bản chuyển từ leonas trước đó từng thêm giới hạn hiệu chỉnh theo tốc độ thấp,
sửa chiều hiệu chỉnh khi lùi, khoảng ngắt đảo hướng 100 ms và giới hạn yaw.
Những thay đổi đó **không được dùng trong bộ điều khiển gialong hiện tại**.
Không mang chúng trở lại nếu người dùng chưa yêu cầu đổi thuật toán.

## 6. UART và tình trạng phần cứng

MCU: STM32F446RE; bán kính bánh 0,034 m; khoảng cách hai bánh 0,175 m;
encoder 900 count/vòng theo driver nguồn.

| Thành phần | Cấu hình |
| --- | --- |
| UART xe | USART1, PA9 TX / PA10 RX, 1500000 baud |
| USB–UART xe đã nhận diện | CH340, `/dev/ttyUSB1`; `/dev/stm32` đang trỏ về cổng này |
| Cổng USB còn lại | CP2102, `/dev/ttyUSB0`; không có chữ ký firmware xe trong lần kiểm tra |
| Motor trái | TIM3 CH3/CH4, PB0/PB1; driver còn phát cùng lệnh trên TIM9 CH1/CH2, PA2/PA3 |
| Motor phải | TIM2 CH3/CH4, PB10/PB2 |
| Encoder trái | TIM4, PB6/PB7; chưa thấy xung trong các kiểm tra trước |
| Encoder phải | TIM8, PC6/PC7; đã có xung khi thử bản đi 5 cm trước đây |
| IMU | ICM20948, đã báo sẵn sàng |

Số cổng USB có thể thay đổi sau cắm lại/reboot; chương trình mặc định dò bằng
chữ ký phản hồi. Không giả định mọi `/dev/ttyUSB*` đều là xe. Chương trình chỉ
gửi lệnh sau khi nhận được `$STATE,BING_SERIAL,1,...` hợp lệ.

Giao thức:

```text
CMD,VEL,<linear_m_s>,<angular_rad_s>\n
CMD,STOP\n
$STATE,BING_SERIAL,1,<seq>,<mode>,<fault>,<left_target>,<right_target>,<imu_ok>,<uptime_ms>,<left_encoder_port>
$TEL,<left_measured_m_s>,<right_measured_m_s>,<heading_deg>,<battery_v>
$IMU,<average_measured_mm_s>,<heading_deg>
```

Mode: 0 dừng, 1 tiến, 2 lùi, 3 trái, 4 phải, 5 lượn. Fault: 0 bình thường,
1 hết lệnh, 2 khung lệnh lỗi. Giới hạn parser: tuyến tính ±0,35 m/s, góc
±3 rad/s; từ chối NaN/Inf và khung không hợp lệ. Encoder trái không có xung
thì số đo vẫn là 0; không thay bằng vận tốc đặt. `$STATE` dùng target đã
giới hạn trước khi đảo cực motor. `$TEL` vẫn theo quy ước encoder nguồn;
cần đối chiếu dấu với chuyển động thật sau đổi cực trước khi dùng odometry. Vì vậy vận tốc trung bình
hai bánh chưa đủ cơ sở để dùng làm odometry chính xác.

## 7. Lỗi terminal vừa sửa và trạng thái Docker

Đã tái hiện hai nguyên nhân:

1. Chạy `make terminal` ở `bing` khi chưa có Makefile trả về
   `No rule to make target 'terminal'`. Đã thêm Makefile chuyển tiếp tại đây.
2. Container `uros-agent` mở `/dev/stm32` = `/dev/ttyUSB1`, chiếm cổng xe và
   tranh dữ liệu với terminal. Đã xác minh bằng `sudo -n fuser -v` rồi dừng nó.

Theo yêu cầu người dùng, sau đó đã chạy:

```bash
docker update --restart=no uros-agent ros2-pi
docker stop -t 3 ros2-pi
```

`uros-agent` đã dừng trước đó. Kết quả kiểm tra cuối: cả hai `running=false`,
`restart=no`; không còn container chạy. Không xóa container hay image.

Nếu UART lại lỗi, kiểm tra tiến trình chiếm cổng trước khi nạp lại firmware:

```bash
docker ps
sudo -n fuser -v /dev/ttyUSB1
```

Không mở nhiều chương trình đọc cùng cổng xe. Lỗi tranh cổng không tự chứng
minh firmware bị hỏng.

## 8. Đã kiểm tra những gì

Trong phiên triển khai đã xác nhận:

- Sau cập nhật chiều/tốc độ: 18 kiểm tra Python và 9 kiểm tra C đạt; C chạy
  với ASan/UBSan. Kiểm tra C mới chạy bộ điều khiển thật + adapter, xác nhận
  bốn hướng, gain ×3 sau ngưỡng quay, đi cong, STOP, timeout và giới hạn.
- Hash thân hàm, hằng số và các file bản sao khớp manifest.
- Build được dù `LIBMICROROS_DIR=/tmp/absent-microros-library`.
- ELF, linker map và compile dependencies của mode gialong không chứa
  liên kết/include micro-ROS.
- OpenOCD nạp `gialong_firmware.bin` và báo `Verified OK`.
- UART `--check` nhận diện xe, IMU sẵn sàng và xác nhận STOP.
- Đọc bo đang chạy: ready=1, mode=0, hai target=0, cả sáu thanh ghi PWM=0.
- Sau sửa lỗi tranh cổng, `make terminal` ngay tại `bing` kết nối được;
  Space/Q dừng và thoát với mã 0, xe xác nhận dừng.

Giới hạn bằng chứng: bản gialong và cập nhật chiều/tốc độ chỉ kiểm tra STOP trên phần cứng. Các
phím chạy được kiểm tra bằng thiết bị serial giả lập; chưa xác nhận xe thật
đi thẳng hoặc rẽ đúng với bản mới. Bản tự đi 5 cm cũ từng được thử và đo
khoảng 4,98–5,05 cm; đó là firmware khác, không dùng kết quả ấy để khẳng định
bản gialong đã được thử chuyển động.

Chạy lại kiểm tra Python từ folder firmware:

```bash
python3 -m unittest discover -s tests -p 'test*.py' -v
```

Các kiểm tra C nằm trong `tests/test_*.c`; kiểm tra gialong dùng stub ở
`tests/gialong_stubs`. Nhật ký triển khai:
[docs/gialong-exact-copy.md](Xe/micro_ros_firmware/docs/gialong-exact-copy.md).

## 9. Bản cũ và lưu ý khi tiếp tục

Các bản giữ riêng để đối chiếu:

- `Standalone/drive_5cm`: tự đi 5 cm một lần, từng dùng encoder phải và gyro.
- `Standalone/serial_control`: bản leonas cũ; hiện chỉ parser UART được dùng
  chung với gialong. README của nó đã ghi rõ đây là bản cũ.
- `Standalone/terminal_control`: điều khiển qua mailbox ST-Link trước đây;
  các target `terminal-swd-*` vẫn nằm trong Makefile firmware.

Đọc `Xe/micro_ros_firmware/AGENTS.md` trước khi sửa code. Nó yêu cầu GitNexus
impact trước khi sửa symbol và detect_changes trước commit. Trong phiên
trước GitNexus không khả dụng; đã thêm module riêng và thay lựa chọn build,
không sửa thuật toán nguồn. Kiểm tra lại khả năng công cụ ở phiên mới.

Repository cha có nhiều thay đổi/xóa và thư mục chưa được track từ trước.
Không reset/clean toàn cây để xử lý chúng. Không có commit hay push được tạo
trong phiên này. Hãy phân biệt các thay đổi hiện tại với dữ liệu có sẵn.

Nếu cần đọc debug qua ST-Link, lấy địa chỉ symbol từ ELF gialong hiện tại;
không dùng địa chỉ RAM cố định của các bản cũ. File cấu hình tạm trong `/tmp`
có thể không còn sau reboot.

## 10. Nhật ký cập nhật đảo chiều / tốc độ ×3 (trạng thái cũ)

Phần này ghi lại lần cập nhật trước; hệ số ×3 đã được gỡ theo mục 12 bên dưới.

Bản mới đã build và nạp bằng `make terminal-flash`, OpenOCD báo `Verified OK`.
`make terminal` từ `bing` kết nối và xác nhận STOP; Space/Q dừng và thoát
mã 0. Đọc bo sau thoát: ready=1, mode=0, cả hai target=0, cả sáu PWM=0,
IMU sẵn sàng. Chưa gửi lệnh chuyển động thực tế trong lần cập nhật này.

`serial_keyboard.py` đã đổi lời mô tả/hiển thị: 0,12 m/s là **lệnh gốc**, tốc độ
bánh ×3 được áp dụng trong firmware. Mapping và giới hạn lệnh UART không đổi.
Bản nguồn `control.c` và 11 file nguồn sao chép vẫn khớp hash đã ghi. Linker
map xác nhận chỉ dùng `motor_output.o`, không liên kết `motor_observer.o`.

Chạy riêng kiểm tra tích hợp chiều/tốc độ từ folder firmware:

```bash
set -e
gcc -std=gnu17 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -IStandalone/gialong_control/Inc -Itests/gialong_stubs \
  -c Standalone/gialong_control/Src/motor_output.c -o /tmp/gialong_motor_output.o
gcc -std=gnu17 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -Itests/gialong_stubs -IStandalone/gialong_control/Inc -ICore/Inc \
  tests/test_gialong_motor_output.c Standalone/gialong_control/Src/control.c \
  /tmp/gialong_motor_output.o -lm -o /tmp/test_gialong_motor_output
ASAN_OPTIONS=detect_leaks=0 /tmp/test_gialong_motor_output
```

Test dùng controller/adapter thật và stub phần cứng; không thay cho kiểm tra
chiều xe, vận tốc đo được hoặc dấu encoder trên xe thật. Không tự đảo dấu
encoder chỉ dựa vào dấu motor. Hai container vẫn bị tắt, `restart=no`.

### Cấu hình tại thời điểm ghi nhật ký (không còn áp dụng)

Người dùng báo tất cả các hướng điều khiển đều ngược với chuyển động mong
muốn. Đã xử lý bằng đảo dấu **cả hai đầu ra motor**, không đảo mapping phím
ở terminal. Nhờ vậy chế độ hiển thị vẫn là ↑ tiến, ↓ lùi, ← trái, → phải.

Thông số hiện tại trong
[motor_output.c](Xe/micro_ros_firmware/Standalone/gialong_control/Src/motor_output.c):

```c
#define MOTOR_DIRECTION (-1.0)
#define MOTOR_SPEED_GAIN 3.0
```

Công thức đầu ra cho từng bánh, với `w` là vận tốc góc bộ điều khiển gialong
tính ra và `w_max` là giới hạn driver 265 RPM:

```text
w_scaled = clamp(3 * w, -w_max, +w_max)
w_driver = -w_scaled
```

Tăng tốc độ sau bộ điều khiển để cả tốc độ đi thẳng, hiệu chỉnh hai bánh,
đi cong và ngưỡng quay tại chỗ đều nhận hệ số ×3. Chỉ tăng lệnh góc ở client
sẽ không đạt hệ số này do ngưỡng quay tối thiểu của nguồn. Không nhân thêm
3 lần ở `serial_keyboard.py`, parser hoặc công thức PID.

| Phím | Lệnh UART gốc mặc định | Vận tốc đặt bánh danh định sau hệ số ×3 |
| --- | --- | --- |
| ↑ | `CMD,VEL,0.120,0.000` | Hai bánh +0,36 m/s |
| ↓ | `CMD,VEL,-0.120,0.000` | Hai bánh −0,36 m/s |
| ← | `CMD,VEL,0.000,1.200` | Trái −0,60; phải +0,60 m/s |
| → | `CMD,VEL,0.000,-1.200` | Trái +0,60; phải −0,60 m/s |
| Space / thoát | `CMD,STOP` | PWM cả hai bên bằng 0 |

Các dấu trong cột cuối là chiều logic mong muốn, trước khi đảo cực gửi
driver. Giá trị đi thẳng là danh định khi không có hiệu chỉnh PID. Đây không
phải vận tốc đã đo trên xe. Khi target vượt giới hạn driver, tốc độ đặt bị
giới hạn thay vì tiếp tục tăng đúng ×3.

Các file liên quan đến lần sửa này, tính từ folder firmware:

- Thêm `Standalone/gialong_control/Src/motor_output.c`.
- Sửa lựa chọn nguồn trong `firmware.mk` để loại adapter cũ
  `Standalone/gialong_control/Src/motor_observer.c` khỏi mode gialong.
- Cập nhật chú thích `Standalone/gialong_control/Inc/motor_observer.h`;
  API adapter giữ nguyên.
- Thêm `tests/test_gialong_motor_output.c` cho kiểm tra tích hợp.
- Đổi mô tả/help/nhãn hiển thị trong `serial_keyboard.py`, không đổi lệnh phím.
- Cập nhật README gialong, `source_manifest.json`, nhật ký triển khai và
  tài liệu bàn giao này.

Thân hàm điều khiển gialong và driver nguồn không bị chỉnh. Firmware đã nạp
là `build/gialong/gialong_firmware.bin`. Chạy từ `bing` bằng `make terminal`;
không cần nạp lại nếu code chưa đổi. Phần cần kiểm tra tiếp trên xe thật là
chiều từng phím, vận tốc đo được và quy ước dấu encoder; encoder trái vẫn
chưa có xung trong kiểm tra cuối.

## 11. Cập nhật hiển thị bản đồ RViz2 trên PC (06/10/2026)

### Yêu cầu mới:
Khi chạy `make terminal` trên Pi thì điều khiển xe bằng phím mũi tên trên terminal Pi, đồng thời hiển thị bản đồ (Map), tia quét LiDAR và vị trí xe trên phần mềm RViz2 chạy trên máy tính cá nhân (PC Windows), không hiển thị GUI trên Pi.

### Hiện trạng mạng và phân tích kỹ thuật:
- **PC kết nối với Pi qua Tailscale VPN**: IP Pi `100.76.225.127`, IP PC `100.87.173.99`.
- Mạng VPN và Docker Desktop (WSL2) trên Windows chặn các gói tin Multicast tìm kiếm tự động (discovery) của ROS 2.
- **Giải pháp áp dụng**: Sử dụng giao thức chuẩn **FastDDS Discovery Server** trên cổng `11811` qua IP Tailscale. Không cần cấu hình file XML phức tạp trên PC.

### Các thay đổi và triển khai:
1. **Khởi chạy trên Pi (`terminal_ros.py`)**:
   - Khi chạy `make terminal`, script `terminal_ros.py` khởi chạy container Docker `agv_ros_lidar` (từ image `agv-rviz:humble`) ở chế độ headless.
   - Container chạy nền `fastdds discovery -i 0 -l 0.0.0.0 -p 11811` và node ROS `lidar_ros_node.py` với `ROS_DISCOVERY_SERVER=127.0.0.1:11811`.
   - Mount cổng phần cứng `-v /dev:/dev` và mount file `lidar_ros_node.py` từ workspace để đọc LiDAR CP2102 (`/dev/ttyUSB0`).
   - Giữ nguyên `serial_keyboard.py` trên host Pi điều khiển STM32 qua `/dev/ttyUSB1`, đồng thời đẩy telemetry trạng thái qua socket UDP cục bộ `127.0.0.1:18765` vào node ROS.
   - Khi thoát (`Q` hoặc `Ctrl+C`), container `agv_ros_lidar` và xe tự động dừng an toàn.
   - Thêm target `make terminal-web` trong `Makefile` nếu muốn dùng lại giao diện web HTML cũ.

2. **Cải tiến Node ROS 2 (`lidar_ros_node.py`)**:
   - **Khắc phục lỗi `Frame [map] does not exist` trong RViz**: Trước đây TF chỉ phát khi có gói telemetry chuyển động. Đã sửa lại để dynamic transform `map -> base_link` và static transform `base_link -> lidar_link` được phát liên tục 20 Hz trong hàm `_tick()`.
   - **Cấu hình QoS Map**: Đặt Durability là `TRANSIENT_LOCAL` và Reliability là `RELIABLE` cho topic `/map`, định kỳ phát 1 Hz để RViz nhận được bản đồ ngay khi vừa kết nối mà không cần chờ xe di chuyển.
   - **Tối ưu đọc UART LiDAR**: Kiểm tra `in_waiting > 0` trước khi đọc để tránh chiếm 100% CPU trên Raspberry Pi.

3. **Cấu hình trên PC Windows**:
   - Cài đặt **VcXsrv / XLaunch**: cấu hình `Multiple windows`, Display `-1`, `Start no client`, **Disable access control** (bắt buộc), bỏ chọn *Native opengl*.
   - Mở tường lửa Windows: `netsh advfirewall firewall add rule name="VcXsrv" dir=in action=allow program="C:\Program Files\VcXsrv\vcxsrv.exe" enable=yes`.
   - Chạy RViz2 trong Docker Windows. Bật `ROS_SUPER_CLIENT=TRUE` để RViz introspection nhìn thấy đầy đủ topic từ FastDDS Discovery Server:
     ```powershell
     docker run -it --rm -e DISPLAY=<IP_WSL>:0.0 -e LIBGL_ALWAYS_INDIRECT=0 -e ROS_DISCOVERY_SERVER=100.76.225.127:11811 -e ROS_SUPER_CLIENT=TRUE -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp osrf/ros:humble-desktop rviz2
     ```
   - Cấu hình RViz2:
     - **Fixed Frame**: `map`
     - **Map**: topic `/map`
     - **LaserScan**: topic `/scan`, Reliability chọn `Best Effort` (sensor data), size `0.05`
   - **TF**: bật hiển thị tọa độ xe `base_link` và `lidar_link`.

## 12. Gỡ hệ số tốc độ bánh ×3

Yêu cầu mới nhất: bỏ hệ số nhân 3 trong adapter điều khiển xe. Trong
`Standalone/gialong_control/Src/motor_output.c`, vận tốc yêu cầu của controller
được giữ nguyên, chỉ giới hạn theo tốc độ tối đa driver và đảo dấu motor như
trước. `serial_keyboard.py` và README gialong đã sửa nhãn để vận tốc hiển thị
không còn được gọi là lệnh gốc nhân 3. Manifest ghi `wheel_speed_gain: 1`.

Build hiện tại chưa nạp lên STM32. Cần chạy `make terminal-build` để biên dịch;
chỉ chạy `make terminal-flash` khi cần cập nhật firmware trên bo. Kiểm tra tích
hợp C được cập nhật theo tốc độ không nhân nhưng chưa chạy trong lần sửa này.


## 13. RViz PC dùng chung logic Web UI (07/10/2026)

Người dùng yêu cầu đưa logic mapping Web UI sang RViz PC và mỗi lần mở RViz
phải bắt đầu map mới. `lidar_ros_node.py` nay dùng trực tiếp `ViewerState`
và serial worker của `LidarViewer` nhưng không mở HTTP. Bù chuyển động,
scan matching và grid mở rộng giữ nguyên như Web. `lidar_ros_bridge.py`
đổi góc clockwise thành góc ROS và chuyển storage north-up thành row-major.
Scan, TF và path dùng cùng frame đã xử lý. `terminal_ros.py` mount toàn bộ
ROOT vào `/opt/agv:ro` để không dùng core cũ bên trong image.

PC thực tế là EndeavourOS Linux tại `leonas@100.68.95.86`. Đã tải
`osrf/ros:humble-desktop` và triển khai `~/.local/bin/rviz-agv`; `rviz2`
cũng gọi launcher này. Launcher dùng host networking, X11 desktop của PC
và Discovery Server Pi `100.76.225.127:11811`. Cấu hình và helper trong
`~/ros2_ws/agv_pi.rviz`, `~/ros2_ws/reset_agv_map.py`. Container PC tên
`agv-rviz-pc` tự xóa khi đóng RViz. Wrapper cũ còn bản sao `*.before-agv`.

Mỗi lần mở, launcher gọi Trigger `/agv/reset_map` trước khi chạy RViz.
Service thay cả ViewerState để xóa grid, path, decoder, scan matching,
pose/yaw origin và lịch sử bù chuyển động; scan đang tính trên state cũ
không thể ghi ngược vào map mới. Nếu service chưa chạy, launcher báo cần
chạy `make terminal` trên Pi trước.

Đã chạy đủ 51 test Python trong container ROS riêng: tất cả đạt, gồm
publisher/subscriber và service reset thật. Trên phần cứng đã xác nhận
LiDAR, telemetry encoder/IMU sống và PC nhận map/scan/TF. Xe được giữ STOP
trong kiểm tra; chưa thử lái xe di chuyển trong phiên này. Chỉ sửa phần
ROS/launcher/test/tài liệu, không sửa hoặc flash firmware. Hướng dẫn:
`docs/rviz-pc-live-map.md`.

## 14. Bù chuyển động và tránh kéo tường (2026-10-07)

Tốc độ mặc định terminal giảm từ 0,36 xuống 0,12 m/s. CommandPath giữ
delta IMU nhỏ khi đang quay tại chỗ, kể cả encoder làm tròn về zero;
target wheel chỉ nhận diện trạng thái đang chạy, không dùng thay encoder.
ScanAssembler lưu phase tia thô (giữ khoảng trống của tia zero), chu kỳ
quét đo được và thời điểm ranh giới đã trừ thời gian UART 115200 baud.
Viewer bù từng tia và chọn pose tại thời điểm kết thúc scan; ngoại suy
telemetry chỉ tối đa 100 ms từ hai mẫu gần nhau.

Khi map đã có >=30 landmark mà scan không khớp, không ghi grid/path hay
tiến anchor đã xác nhận. Cờ trưởng thành giữ nguyên kể cả khi pose dự
đoán rời vùng landmark, tránh quay lại bootstrap làm hỏng tường cũ.
Scan và pose dự đoán vẫn hiện; trạng thái mapping là unmatched. Reset
ViewerState cũng xóa cờ này. Logic dùng chung Web và ROS.

Đã chạy đủ 59 test trong container Humble: tất cả đạt, gồm giữ tường khi
quay/đi thẳng, khoảng trống tia zero, trễ UART, pivot encoder zero,
scan không khớp và mất toàn bộ landmark gần pose. Chưa kiểm chứng khi
lái xe thật; lần kiểm tra cuối /dev/serial/by-id không có thiết bị và
ROS chưa chạy. Chạy lại make terminal rồi mở rviz2 trên PC để áp dụng.

## 15. Phục hồi map khi mất khớp (2026-10-07)

User xác nhận scan và mũi tên vẫn sống nhưng map/path ngừng. Cơ chế từ
chối frame giữ cả hai; tracking chỉ tìm correction <=0,13 m, 0,08 rad
nên có thể không tự phục hồi khi odometry ra khỏi cửa sổ này. Thêm tìm
lại pose rộng hơn sau >=3 unmatched frame, giới hạn một lần/giây.
Recovery dùng geometry với prior yếu hơn nhưng giữ kiểm tra map >=60%
inlier, >=30 điểm, RMS <=6 cm; không tự ghi odometry vào map khi thất bại.
Trạng thái thành công `relocalized`; tiếp tục cập nhật anchor/map/path.
Test thực với cloud phòng: lệch 0,4 m và 0,18 rad không tracking được,
recovery tìm lại được; cloud không liên quan vẫn bị từ chối. Container
đang chạy cần khởi động lại make terminal để nạp code mới.

Review sửa thêm nhánh chọn correction zero: chỉ được giữ pose dự đoán
nếu chính baseline cũng đạt ngưỡng inlier/error của map; tránh bỏ kết
quả recovery hợp lệ rồi chấp nhận pose cũ sai. Test regression đã tái
hiện lỗi trước sửa. Bộ Humble cuối cùng có 62 test.
