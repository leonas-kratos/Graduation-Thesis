# Bàn giao dự án xe cho AI tiếp theo

Cập nhật: 04/10/2026. Tài liệu ghi trạng thái cuối phiên làm việc; hãy kiểm tra
lại thiết bị và tiến trình đang chạy trước khi thao tác phần cứng.

## 1. Yêu cầu của người dùng và trạng thái hiện tại

Người dùng muốn điều khiển xe bằng các phím mũi tên trên terminal. Ban đầu người dùng yêu cầu **chép nguyên cơ chế đi thẳng và rẽ từ bản gialong,
chỉ bỏ micro-ROS**. Yêu cầu mới nhất: mọi hướng trên xe đang ngược nên cần
**đảo chiều cả bốn phím và tăng vận tốc bánh lên 3 lần**. Bản mới giữ nguyên
thân hàm/PID/driver nguồn, thêm adapter đầu ra đảo dấu và nhân 3 sau tính toán.

Đã thực hiện, build và nạp bản đó vào STM32. Terminal kết nối qua USB–UART,
không dùng micro-ROS Agent. Lỗi `make terminal` đã được sửa. Theo yêu cầu tiếp
theo của người dùng, cả hai container `uros-agent` và `ros2-pi` đã dừng và được
đặt `restart=no`. Không tự bật lại chúng khi chạy terminal.

Tại thời điểm bàn giao không có yêu cầu triển khai nào còn dang dở. Vấn đề
phần cứng đã biết: encoder trái chưa có xung; người dùng chưa biết động cơ
đang cắm vào cổng số nào trên bo.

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

Lệnh tiến/lùi gốc mặc định 0,12 m/s; lệnh quay gốc mặc định 1,2 rad/s.
Sau adapter ×3, vận tốc đặt đi thẳng danh định là 0,36 m/s và quay tại chỗ
mặc định là 0,60 m/s mỗi bánh. Đây là vận tốc đặt, chưa có đo xác nhận mới.
Adapter còn đảo dấu cả hai motor; không đổi mapping phím ở máy tính.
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
| `Standalone/gialong_control/Src/motor_output.c` | Adapter đang dùng: nhân vận tốc bánh ×3, giới hạn theo driver rồi đảo dấu đầu ra motor |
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
tương ứng. Adapter đang dùng là `motor_output.c`: nhân vận tốc góc bánh lên 3, giới hạn
về ±265 RPM, ghi target theo chiều mong muốn rồi đảo dấu khi gọi driver.
Adapter cũ `motor_observer.c` chỉ quan sát còn được giữ để đối chiếu, không
được liên kết cùng adapter mới. Không nhân PWM lên 3 vì PWM–vận tốc phi tuyến.
Các tham số đầu vào terminal vẫn là lệnh gốc; không tăng thêm 3 lần ở client.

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
nhân 3/giới hạn trước khi đảo cực motor. `$TEL` vẫn theo quy ước encoder nguồn;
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

## 10. Kết quả cập nhật đảo chiều / tốc độ ×3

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

### Cấu hình cần giữ khi tiếp tục chỉnh xe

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
