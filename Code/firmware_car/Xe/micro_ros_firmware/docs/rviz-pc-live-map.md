# Bản đồ trực tiếp trên RViz2 của PC

Chạy ở workspace `bing` trên Pi:

```bash
make terminal
```

Trên PC `leonas@100.68.95.86`, chạy:

```bash
rviz-agv
```

Trên PC này, lệnh `rviz2` cũng được cấu hình gọi cùng launcher.

Launcher dùng RViz Humble để khớp ROS trên Pi. Mỗi lần mở, launcher gọi
service `/agv/reset_map`: xóa bản đồ, scan matching, đường đi và đặt lại gốc
vị trí/yaw rồi mới mở cửa sổ. Vì vậy đóng rồi mở RViz bắt đầu phiên mapping
mới. Pi phải chạy `make terminal` trước để service sẵn sàng.

Code launcher được lưu ở `rviz-agv`, helper ROS ở `reset_agv_map.py`.
Bản triển khai trên PC là `~/.local/bin/rviz-agv`, cấu hình hiển thị và helper
nằm trong `~/ros2_ws`. Các wrapper cũ có bản sao lưu `*.before-agv`.

Giữ terminal trên Pi mở khi lái xe. Phím mũi tên điều khiển xe; Space dừng;
Q hoặc Ctrl+C dừng xe và tắt node ROS. Phiên terminal chuyển telemetry encoder
và IMU vào UDP `127.0.0.1:18765`. Không mở hai phiên đọc cùng UART xe hoặc LiDAR.

Tốc độ tiến/lùi mặc định là 0,12 m/s. Bù chuyển động giữ thời điểm tia theo
góc quét gốc, kể cả khoảng trống do zero return, bù thời gian truyền và tồn
đọng UART, đồng thời dùng lịch sử IMU/encoder để đưa tia về cùng pose. Quay
chậm vẫn giữ yaw IMU khi encoder lượng tử hóa về 0; target chỉ nhận diện hoạt
động, không thay vận tốc đo để tính quãng đường. Nội suy/extrapolate pose chỉ
cho phép tối đa 100 ms sau mẫu mới nhất và không qua telemetry bị ngắt lâu.

Khi đã có ít nhất 30 landmark và scan mới không khớp đủ, trạng thái mapping
là `unmatched`: vẫn hiện scan/pose ước lượng, nhưng không ghi tia đó vào grid
hoặc đổi anchor đã xác nhận. Cơ chế này tiếp tục áp dụng nếu xe dừng sau một
đoạn odometry chưa được xác nhận; dừng xe không tự chấp nhận pose sai.

Node `lidar_ros_node.py` dùng trực tiếp `ViewerState` trong `lidar_viewer.py`:
giải mã scan đầy đủ, bù chuyển động từng tia, scan matching, giữ pose khi xe
dừng và mở rộng bản đồ đều dùng cùng logic với Web UI. Worker đọc LiDAR chạy
riêng để scan matching không chặn nhận telemetry. Chế độ ROS không mở HTTP.

`lidar_ros_bridge.py` đổi góc LiDAR từ chiều kim đồng hồ sang chiều dương ROS,
đồng thời đổi ô bản đồ từ lưu trữ north-up của Web sang row-major của ROS.
Scan, TF và đường đi lấy từ cùng frame đã xử lý. Khi LiDAR/telemetry mất hoặc
quá cũ, các tia cũ bị xóa; bản đồ đã tích lũy vẫn giữ.

RViz dùng Fixed Frame `map`, Map `/map` Reliable/Transient Local, LaserScan
`/scan` Best Effort, Path `/path`, và TF `map -> base_link -> lidar_link`.
Discovery Server trên Pi là `100.76.225.127:11811`. Container trên Pi mount
toàn bộ thư mục firmware vào `/opt/agv:ro` để dùng đúng code đang sửa, không
dùng bản core cũ đóng sẵn trong image.

Kiểm tra Python trên Pi:

```bash
cd Xe/micro_ros_firmware
python3 -m unittest discover -s tests -v
```

Test `test_lidar_ros_node.py` cần môi trường ROS và được chạy trong image
`agv-rviz:humble`. Test kiểm tra bản đồ, scan, pose và việc xóa scan cũ bằng
publisher/subscriber ROS thật. Các test còn lại chạy bằng Python trên host.
# Khi scan vẫn chạy nhưng map và đường đi đứng

Trạng thái `mapping unmatched` nghĩa là scan không khớp map đã xác nhận;
map và đường đi giữ nguyên để tránh kéo tường. Sau ba frame bị từ chối,
node thử tìm lại pose trong vùng rộng hơn (khoảng 0,5 m, 20 độ), tối đa
một lần mỗi giây. Chỉ tiếp tục ghi map khi vượt kiểm tra độ khớp cũ;
log báo `mapping relocalized` khi phục hồi. Nếu vẫn không tìm được pose,
dừng xe và quay lại vùng đã scan để tăng phần tường chung giữa scan và map.
