# Điều khiển xe bằng terminal

Đây là bản ST-Link trước khi chuyển cơ chế UART từ leonas. Bản UART đang dùng
`make terminal` được hướng dẫn tại [serial_control](../serial_control/README.md).

Giữ nguyên dây USB ST-Link nối máy với STM32 và cấp nguồn động cơ như khi chạy
thử 5 cm. Bản này dùng ST-Link để gửi lệnh trực tiếp; không cần ROS hoặc USB–UART.
Xe đứng yên khi bật nguồn/reset, chờ hiệu chuẩn IMU rồi nhận lệnh.

Từ thư mục firmware:

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
make terminal-swd-flash
make terminal-swd
```

Chỉ cần nạp một lần; lần sau chạy `make terminal-swd`. Hoặc từ thư mục bất kỳ:

```bash
python3 /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware/terminal_teleop.py
```

| Phím | Lệnh |
| --- | --- |
| ↑ | Tiến |
| ↓ | Lùi |
| ← | Xoay trái tại chỗ |
| → | Xoay phải tại chỗ |
| Space | Dừng ngay |
| Q / Ctrl+C | Dừng và thoát |

Giữ phím để tiếp tục chạy. Terminal không có sự kiện thả phím: chương trình
gửi dừng sau 650 ms kể từ sự kiện phím cuối. Nếu mất kết nối hoặc chương trình
bị đóng đột ngột, STM32 dừng sau 300 ms kể từ lệnh mới cuối cùng. Space gửi lệnh
dừng ngay trong vòng lặp kế tiếp; đảo hướng có khoảng ngắt 100 ms.

Tốc độ đặt của mỗi bánh là 0,12 m/s; chưa có encoder trái nên đây không phải bộ
điều khiển tốc độ hai bánh bằng encoder. IMU hỗ trợ giữ hướng khi tiến/lùi.
Không mở STM32CubeIDE/OpenOCD khác cùng lúc. Qua SSH dùng `ssh -t` để có terminal.
Cần `python3`, `openocd`, `arm-none-eabi-nm` và quyền truy cập USB ST-Link.

Kiểm tra kết nối mà không chạy xe:

```bash
python3 terminal_teleop.py --check
```

Giữ `build/terminal/micro_ros_firmware.elf` khớp với bản đã nạp; chương trình
tìm địa chỉ mailbox từ ELF và kiểm tra chữ ký firmware trước khi cho điều khiển.
OpenOCD chỉ mở cổng TCL trên localhost:6767. Có thể đổi bằng `--tcl-port 6768`.

Khôi phục bản chạy 5 cm (xe sẽ tự chạy sau reset):

```bash
make build
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
  -c "program Debug/micro_ros_firmware.bin verify reset exit 0x08000000"
```
