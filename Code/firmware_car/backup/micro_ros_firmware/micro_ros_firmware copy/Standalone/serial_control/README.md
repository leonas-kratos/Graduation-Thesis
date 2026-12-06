# Bản UART chuyển từ leonas trước đây

Module này lưu bản chuyển trước đây từ `leonas/firmware_serial` để đối chiếu.
Các lệnh `make terminal-build`, `make terminal-flash` và `make terminal` hiện
chọn [bản gialong giữ nguyên điều khiển](../gialong_control/README.md).
Xem hướng dẫn đó để nạp và điều khiển bằng phím mũi tên.

Bản leonas lưu ở đây có khoảng ngắt đảo hướng 100 ms, giới hạn hiệu chỉnh theo
tốc độ thấp và công thức hiệu chỉnh khi lùi đã thay đổi. Các thay đổi này chỉ
thuộc bản cũ; bản gialong đang dùng giữ nguyên thuật toán nguồn.

Muốn biên dịch riêng bản cũ:

```bash
make -f firmware.mk firmware SERIAL_CONTROL=1 BUILD_DIR=build/serial
```

`protocol.c` / `protocol.h` được dùng chung cho lớp UART của bản gialong:
1500000 baud, lệnh `CMD,VEL,<linear>,<angular>` và `CMD,STOP`, phản hồi
`$STATE,BING_SERIAL,1,...`, `$TEL` và `$IMU`. Chương trình terminal chỉ gửi lệnh
sau khi nhận diện chữ ký của xe. Encoder trái chưa có xung được báo bằng số đo
0; không thay số đo bằng vận tốc đặt.
