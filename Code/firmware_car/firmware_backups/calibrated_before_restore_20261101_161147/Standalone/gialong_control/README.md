# Firmware UART cho terminal-web

## Cấu hình hiện tại

| Phím | Lệnh UART | Hướng theo quy ước xe |
| --- | --- | --- |
| ↑ | `CMD,VEL,0.120,0.000` | Tiến |
| ↓ | `CMD,VEL,-0.120,0.000` | Lùi |
| ← | `CMD,VEL,0.000,0.610` | Quay trái |
| → | `CMD,VEL,0.000,-0.610` | Quay phải |
| Space / Q / Ctrl+C | `CMD,STOP` | Dừng |

Tốc độ mặc định tiến/lùi 0,12 m/s để dựng map; có thể chọn `--speed` tới
0,36 m/s. Quay tại chỗ đặt riêng **15 RPM/bánh**,
~0,0534 m/s mỗi bánh, ~0,6104 rad/s (34,97°/s) cho thân xe. Đây là mục
tiêu; tốc độ đo từ encoder/IMU không bị thay bằng tốc độ đặt.

Chiều được chuẩn hóa tại firmware: `MOTOR_DIRECTION = -1` trong
`Src/motor_output.c`, áp dụng một lần cho cả vận tốc và PWM quay. Terminal
không đảo riêng phím nào. Dấu encoder hai bánh = +1, yaw gyro = +1 theo
quy ước xe: tiến dương, lùi âm, quay trái yaw dương. Các cấu hình cũ đảo
riêng phím xoay, encoder -1 hoặc gyro -1 đã được thay thế đồng bộ.

Giới hạn UART `SERIAL_MAX_LINEAR_SPEED = 0.36` trong
`Standalone/serial_control/protocol.h` nhận được cả ±0,36 m/s. Giới hạn cũ
0,35 từng khiến xe từ chối lệnh mới và dừng với fault=2.

Bù hướng IMU giữ vận tốc trung bình đã đặt, dùng cùng quy tắc khi tiến/lùi;
giới hạn bù để không tự đảo chiều một bánh khi đi thẳng. Nhánh đi thẳng
thêm PI vận tốc riêng từng bánh trên feedforward (P=18, I=16), lọc encoder
80 ms, tích phân tối đa ±8 điểm PWM và tổng bù tối đa ±12 điểm PWM.
Chỉ bật khi cả hai encoder đã có xung; reset khi dừng/đổi chế độ/đổi chiều.
Gyro heading dùng bù bias học khi đứng yên; không tích lũy yaw khi lệnh
dừng/watchdog và hai bánh đứng yên. Minimum 4 RPM giữ nguyên. Mục tiêu quay 15 RPM có hằng số riêng nên không
thay tốc độ đi. Quay dùng phản hồi tốc độ gyro, PWM base 56%, P=70, I=20,
giới hạn 68%. Độ lệch gyro được học chậm lúc đứng yên. Khi không có IMU,
PWM quay 18% có thể không đủ thắng ma sát.

Nhánh quay tăng PWM tối đa 5 điểm phần trăm mỗi 20 ms, giảm tối đa 8
điểm mỗi 20 ms. Khi đổi chiều bánh, cắt PWM và nghỉ 80 ms trước khi
tăng theo chiều mới. Gyro quay được lọc với hằng số thời gian 80 ms để
giảm thay đổi PWM do nhiễu. STOP/watchdog và cắt quá tốc vẫn cắt ngay.
Nhánh feedforward đi thẳng giữ nguyên tốc độ và cách xuất PWM.

## Encoder và log

Sơ đồ `image/STM32_F4_STUDY_KIT_SCHE.pdf`: motor PA2/PA3 dùng J8,
encoder ENC3/ENC4 là PA6/PA7. Bánh trái đọc bằng EXTI hai cạnh và quadrature
để không chiếm TIM3 đang phát PWM. Tự chọn đầu có ít nhất bốn xung hợp lệ:
J8/PA6/PA7 (id 2), J9/PB6/PB7/TIM4 (id 3), J7/PA0/PA1/TIM5 (id 1).
Đã đọc được J8 trên xe. Bánh phải PC6/PC7 TIM8, đọc độc lập.

Các đầu encoder có pull-up; timer lọc mức 4. Bộ đếm chạy liên tục, đọc
chênh lệch có xử lý tràn, không reset mỗi chu kỳ. Không khởi tạo UART4
để PA0/PA1 dành cho encoder. Không thay encoder trái bằng xung bánh phải.

Encoder/IMU in định kỳ cả khi đang điều khiển, mỗi loại một dòng CRLF.
Log điều khiển in khi bấm. `$STATE,BING_SERIAL,2,...` báo target và mặt nạ
hai bánh có xung; số 2 là định dạng telemetry. `$TEL` chứa tốc độ đo, yaw,
pin; `$ENC` chứa delta xung hai bánh và id đầu encoder trái. Yaw chuẩn hóa
về [-180,180] độ.

## Chạy và nạp

```bash
cd /home/gialong-pi/uwb/uwb_robot_localization/bing/Xe/micro_ros_firmware
make terminal-flash
make terminal-web
```

Bản hiện tại đã build/nạp `Verified OK`. Mở lại `make terminal-web` để
đồng bộ ánh xạ phím với firmware vừa nạp. `terminal-web` không tự nạp;
`terminal-flash` build/nạp qua ST-Link. Có thể chọn `PORT=/dev/ttyUSB1`
hoặc tốc độ đi bằng `python3 terminal_session.py --speed 0.24`.

Thả phím dừng sau khoảng 0,65 s; firmware dừng khi quá 500 ms không có
lệnh mới. Khi nghỉ lâu fault=1 là watchdog hết hạn, lệnh mới hợp lệ đưa
fault về 0.

## Bằng chứng kiểm tra

Lần thử cả bốn phím và xác nhận trực tiếp bên dưới thực hiện ở mức quay
8 RPM. Bản hiện tại quay 15 RPM và thêm làm mượt PWM, giữ toàn bộ ánh xạ/dấu.

Lần xác nhận bốn hướng trước đã qua 47 kiểm tra Python và 4 chương trình C
(controller, motor output, encoder, UART parser). Thử cả bốn phím từ `KeyDecoder` và
`SerialVehicle.send`: mỗi hướng có mode đúng, fault=0; encoder có dấu
khớp target, yaw trái tăng/phải giảm. Sau thử target và vận tốc đo hai
bánh về 0, STOP xác nhận. Người dùng đã quan sát và xác nhận cả bốn
hướng đúng theo đầu xe. Log/hash binary: `build/gialong/four_arrows_verification.json`.

Các artifact `encoder_turn_verification.json`, `speed036_verification.json`
và `turn44_verification.json` là bằng chứng của các cấu hình trước.
`source_manifest.json` lưu hash nguồn, hash bản hiện tại và các điều chỉnh.

Bản quay 15 RPM làm mượt đã qua hai chương trình C, 10 kiểm tra host Python
và hai kiểm tra manifest. Thử phần cứng chỉ quay hai chiều và đảo quay
trực tiếp, fault=0, hai encoder có xung, cuối cùng STOP và vận tốc đo về 0.
Log/hash: `build/gialong/turn15_smooth_verification.json`. Cảm giác mượt
cần người dùng đánh giá khi chạy `make terminal-web`.

## Cập nhật đi thẳng và map mở rộng

Firmware đã thêm PI encoder để bù chênh lệch vận tốc thực giữa hai bánh
khi tiến/lùi; tốc độ đặt vẫn 0,36 m/s, quay vẫn 15 RPM và dùng ramp trước.
Web dùng encoder thực, thời gian mẫu uptime xe và gyro để tính quãng đường.
Map giữ độ phân giải 4 cm, mở rộng theo khối 64 ô, sao chép nguyên các
ô cũ theo tọa độ thế giới. Lượt quét khớp với landmark đã xác nhận
trong map thay vì cộng dồn sai số chỉ giữa hai scan liên tiếp. Vật cản
cần ít nhất hai quan sát; tia free cùng scan không xóa ô đang có hit.
Trang vẽ theo bounds thực, cùng tỷ lệ hai trục và có thước đo mét.

Bản này chỉ biên dịch firmware/kiểm tra cú pháp Python/JavaScript và nạp,
không thử chuyển động hay chạy bộ test theo yêu cầu người dùng tự thử.
Các bằng chứng thử quay/bốn hướng phía trên thuộc bản trước. Artifact
hiện tại: `build/gialong/straight_map_update.json`. Chạy lại
`make terminal-web` và tải lại trang để dùng dữ liệu/map mới.

## Hieu chuan van toc UWB 146 mm/s

Ban ngay 2026-11-01 ap dung he so 146/332.31 tai phep doi xung encoder,
de phan hoi toc do va $IMU cung dung van toc da hieu chuan. Mac dinh
serial_keyboard.py la 0.146 m/s; gioi han va dieu khien quay giu nguyen.
Chi da build va kiem thu host; can nap firmware va do lai tren xe.
Chi tiet: ../../../../forPi_qvu/speed_bandwidth.md.
