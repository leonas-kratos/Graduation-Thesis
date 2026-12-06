# Bản gialong bỏ micro-ROS, đảo chiều motor và tăng tốc độ bánh ×3

Cập nhật theo yêu cầu mới ngày 04/10/2026: mọi hướng điều khiển trên xe đang
ngược, nên bản build hiện dùng `Src/motor_output.c` để đảo cực cả hai động cơ
và nhân **vận tốc bánh sau bộ điều khiển** lên 3 lần. Các phím giữ ý nghĩa
↑ tiến, ↓ lùi, ← trái, → phải. Lệnh gốc đi thẳng 0,12 m/s tạo vận tốc đặt bánh
0,36 m/s; lệnh quay mặc định tạo vận tốc đặt 0,60 m/s mỗi bánh, thay cho 0,20.
Giới hạn driver gốc 265 RPM vẫn áp dụng (khoảng 0,944 m/s mỗi bánh).

Nguồn bạn cung cấp là `gialong/micro_ros_firmware/micro_ros_stm32cubemx_utils`.
Thư mục đó chỉ có thư viện/ví dụ micro-ROS. Hàm điều khiển xe thực tế nằm trong
folder cha: `Core/Src/project/ros/diff_drive_node.c`.

Đã chép **nguyên thân hàm `Ros_DiffDriveNode_StepControl`** sang `Src/control.c`,
đổi tên hàm thành `GialongControl_Step`. Các hệ số và nhánh điều khiển giữ nguyên:

- PID giữ hướng: Kp=1,80; Ki=0,40; Kd=0,08.
- Tích phân ±0,3; hiệu chỉnh vận tốc bánh ±0,18 m/s.
- Tiến và lùi dùng đúng hai nhánh công thức của nguồn.
- Quay tại chỗ dùng hai bánh ngược chiều, tối thiểu 0,20 m/s.
- Vừa đi vừa cua: `v_left = v - omega*B/2`, `v_right = v + omega*B/2`.
- Mất lệnh **hơn** 500 ms thì dừng; giữ cách xử lý dt của tác vụ gốc.

Không dùng giới hạn PID theo tốc độ thấp, công thức lùi sửa lại, khoảng ngắt
đảo hướng hoặc giới hạn yaw của bản chuyển từ leonas trước đó.

Motor/PWM, encoder, IMU, ICM20948, pin và thông số bánh được chép từ gialong
vào `Src/project` / `Inc/project`. Chỉ thay kiểu ROS `Vector3` bằng struct ba
`double` tương đương. `source_manifest.json` ghi đường dẫn và SHA256 từng file,
thân hàm điều khiển và các hằng số để kiểm tra độ nguyên vẹn.

Các phần bỏ: ROS node, subscriber `/cmd_vel`, executor, publisher và thư viện
micro-ROS. Phần nhận lệnh được nối với chương trình phím mũi tên qua UART đã có.
Adapter `motor_output.c` ghi vận tốc đặt đã nhân 3/giới hạn cho phản hồi,
rồi gọi driver gốc với dấu ngược lại. `motor_observer.c` lưu adapter cũ truyền
nguyên tham số, hiện bị loại khỏi build gialong. Không nhân duty PWM lên 3 vì
quan hệ PWM–vận tốc là phi tuyến. Hash thân hàm và các driver nguồn vẫn giữ nguyên. Watchdog, HAL/FreeRTOS và giao thức terminal là lớp chạy trên bo.

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
make terminal-flash
make terminal
```

↑/↓ tiến/lùi, ←/→ quay tại chỗ; Space dừng; Q/Ctrl+C dừng và thoát.
Thả phím dừng sau khoảng 0,65 s; mất kết nối/lệnh thì STM32 dừng sau khoảng
0,5 s. Cổng xe tự nhận diện, UART 1500000 baud. Nếu cần chọn cổng:

```bash
make terminal PORT=/dev/ttyUSB1
```

Build mới ở `build/gialong/gialong_firmware.*`, **không cần header, thư viện hoặc
agent micro-ROS**. Driver sử dụng chân encoder trái TIM4 và phải TIM8 đúng bản
gialong. Encoder trái chưa có xung sẽ hiển thị 0; không thay số đo bằng lệnh đặt.
Nguồn gialong không bị sửa; các bản 5 cm, leonas và ST-Link trước đó được giữ
riêng để đối chiếu. Chạy kiểm tra kết nối/dừng: `python3 serial_keyboard.py --check`.

Phần hiển thị terminal gọi 0,12 m/s là **lệnh gốc**, ghi rõ tốc độ bánh được
nhân 3 trong firmware. Các tham số `--speed` / `--turn` vẫn là đầu vào gốc;
không nhân 3 thêm ở máy tính. `$STATE` báo target đã nhân 3/giới hạn theo chiều
mong muốn; `$TEL` giữ số đo encoder với quy ước dấu của nguồn, cần đối chiếu
chiều trên xe thật trước khi dùng làm odometry.

Kiểm tra tích hợp mới: `tests/test_gialong_motor_output.c` chạy bộ điều khiển
thật cùng adapter, giả lập ở ranh giới phần cứng để kiểm tra bốn hướng, hệ số
3 sau ngưỡng quay, đi cong, STOP, timeout và giới hạn tốc độ.
