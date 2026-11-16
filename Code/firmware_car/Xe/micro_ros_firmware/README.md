# STM32F446RET6 Micro-ROS Firmware Repository

## Description
This repository contains the firmware for the STM32F446RET6 multifunctional development board, developed by Nguyen Tuan Anh and contributed by Nguyen Quoc Trung as part of an undergraduate thesis. The firmware is built using the FreeRTOS API and integrates micro-ROS utilities from [micro_ros_stm32cubemx_utils](https://github.com/micro-ROS/micro_ros_stm32cubemx_utils). All the software used was built around the ROS2 Humble Distro.

![The board functionality](image/PCB_description.jpg)

Schematic of the board can be found here [The board schematic](image/STM32_F4_STUDY_KIT_SCHE.pdf)
## Installation
To clone the repository, run:
```bash
 git clone https://github.com/trungnguyen0503/micro_ros_firmware.git
 ```

## Setup Instructions
1. **Prerequisites**:
   - Install [ROS 2 Humble Hawksbill](https://docs.ros.org/en/humble/Installation.html) on Ubuntu 22.04 LTS.
   - Install [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) or a compatible IDE.
   - Install the micro-ROS agent into the ROS2 workspace [micro-ROS setup](https://github.com/micro-ROS/micro_ros_setup).

3. **Build the Firmware**:
   - Navigate to the cloned repository: `cd micro_ros_firmware`
   - Open the project in STM32CubeIDE or use the provided build scripts (e.g., `make`).
   - Configure the micro-ROS agent and build the firmware following the instructions (FOLLOW the "Using this package with STM32CubeIDE" part) inside the [micro_ros_stm32cubemx_utils](https://github.com/micro-ROS/micro_ros_stm32cubemx_utils).

4. **Flash the Firmware**:
   - Connect the STM32F446RET6 board via a debugger (e.g., ST-Link).
   - Flash the compiled firmware (if needed) using STM32CubeIDE or a tool like [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html).

5. **Connect to the PC or SBC**
   - Remove the debugger after finishing flashing the board.
   - Using an USB type-C cable to connect the UART port on the board to USB slot on PC or SBC. Make sure to switch OFF if you use the external power source (e.g battery, DC adapter). 

## Some test commands:
1) Init micro ros agent, with the deffault 1500000 baud rate in the code 
```bash
ros2 run micro_ros_agent micro_ros_agent serial -b 1500000 --dev /dev/ttyUSB0
```
2) Check the existing nodes inside the dev board.
```bash
ros2 node list
```
3) Check the existing topics inside the dev board.
```bash
ros2 topic list
``` 
## Example Output
Below is a screenshot of the firmware running on the STM32F446RET6 board, if the log doesnt look like this, press RESET button to re-establish the session.

![Firmware Screenshot](image/done.png)
![RQT_graph](image/ROS2_data.jpg)
![example_robots](image/robots.jpg)

## Điều khiển xe và xem LiDAR 2D bằng trình duyệt

Kết nối UART xe CH340 và LiDAR CP2102, sau đó chạy `make terminal-web` trong terminal tương tác. Lệnh này in địa chỉ trang LiDAR; mở địa chỉ đó trên Pi hoặc máy cùng mạng. Phím mũi tên lái xe, Space dừng, Q hoặc Ctrl+C thoát. Khi thoát, chương trình gửi STOP và đóng trình xem. `make terminal-web` dùng cùng điều khiển UART và tốc độ quay 15 RPM với `make terminal`.

Terminal in hai dòng `[ENCODER]` và `[IMU]` mỗi giây; dòng `[ĐIỀU KHIỂN]` chỉ in khi nhận phím.

Sau khi đổi firmware điều khiển, nạp một lần rồi chạy giao diện web:

```bash
make terminal-flash
make terminal-web
```

Cần `python3-serial` trên Pi. LiDAR mặc định được tìm qua `/dev/serial/by-id/` có CP2102. Có thể chỉ rõ cổng xe, LiDAR và cổng web:

```bash
make terminal PORT=/dev/ttyUSB1 LIDAR_PORT=/dev/ttyUSB0 VIEW_PORT=8765
```

Trang hiển thị map 2D tích lũy, đường đi/quãng đường từ vận tốc encoder đo thực và gyro, cùng pin. Map lưu ô theo tọa độ thế giới cố định ở độ phân giải 4 cm; vùng lưu và khung nhìn tự mở rộng theo vùng đã đi/quét, không dịch chuyển dữ liệu cũ. Trang có thước đo mét. Lượt quét mới được khớp với vật cản đã xác nhận trong map; mỗi ô chỉ cập nhật một lần trong mỗi vòng quét, ưu tiên ô có tia phản hồi. Map vẫn là ước lượng cục bộ, chưa có loop closure. Nếu chưa cắm LiDAR, trang vẫn mở và báo trạng thái mất kết nối.

Lượt quét hiện tại có điểm/tia xanh nhạt; tất cả tia xuất phát từ chấm vàng
trên mũi tên xe, cùng vị trí/khung dữ liệu LiDAR. Map đỏ là vật cản đã lưu
theo tọa độ thế giới, không dịch về mũi tên khi xe di chuyển.

Sau khi cập nhật, chạy lại `make terminal-web` và mở đúng link mới có
`?v=...&session=...` được in ra. Trang/API kiểm tra cùng bản hiển thị;
trang mới tự tải lại khi phiên bản server thay đổi.

Vùng đã biết được giữ nguyên khi ra ngoài tầm quét. Tia đi xuyên qua ô
xác nhận ô trống ngay và xóa vật cản cũ tại ô đó (ô có phản hồi trong cùng
lượt quét được ưu tiên để giữ mép vật cản). Một vật cản mới cần hai lượt
phản hồi liên tiếp; ở ô đã từng xác nhận trống cần ba lượt. Trong lúc
chờ xác nhận, vùng trống giữ màu xám; các điểm nhiễu rời rạc không đổi map.
Ô không được quan sát không bị giảm bằng chứng/xóa theo thời gian.
