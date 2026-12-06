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

## Điều khiển xe và xem LiDAR 2D

Cài `pyserial` nếu máy chưa có (`python3 -m pip install pyserial`), kết nối UART xe và LiDAR, rồi chạy `make terminal` trong terminal tương tác. Lệnh này in URL của trang LiDAR; mở URL đó bằng trình duyệt trên máy cùng mạng. Bàn phím trong terminal vẫn điều khiển xe bằng phím mũi tên, Space để dừng, Q hoặc Ctrl+C để thoát. Khi thoát, chương trình gửi lệnh STOP và đóng trình xem.

Mặc định trang nghe ở cổng 8765. Chương trình tự nhận diện UART xe qua chữ ký firmware và chọn LiDAR CP2102 qua `/dev/serial/by-id/`. Có thể chọn cổng rõ ràng khi cần:

```bash
make terminal PORT=/dev/ttyUSB1 LIDAR_PORT=/dev/ttyUSB0 VIEW_PORT=8765
```

Trang hiển thị vòng quét LiDAR mới nhất, trạng thái kết nối, tốc độ điểm, điện áp pin và **đường ước tính từ lệnh**. Đường này tích phân tốc độ bánh mục tiêu do firmware báo về; nó không phải quãng đường đo từ encoder hoặc bản đồ SLAM đã hiệu chỉnh. Khi không có LiDAR, trang vẫn mở nhưng báo mất kết nối; khi dữ liệu quét cũ, điểm quét cũ sẽ ẩn đi. Nếu cổng web bị chiếm, `make terminal` báo lỗi trước khi bắt đầu điều khiển xe.
