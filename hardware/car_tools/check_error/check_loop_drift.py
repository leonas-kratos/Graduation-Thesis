#!/usr/bin/env python3
"""
Đo sai số trôi dạt khép vòng (Loop Closure Drift Test) của SLAM và LiDAR.
Quy trình:
1. Đánh dấu vạch xuất phát thực tế của xe trên sàn nhà.
2. Bắt đầu đo (ghi nhận mốc 0, 0, 0).
3. Lái xe chạy một vòng (quanh phòng hoặc đường đi).
4. Lái xe dừng lại đúng vạch xuất phát ban đầu và nhấn Enter.
5. Chương trình tính tổng quãng đường chạy, sai số trôi dạt tọa độ và góc xoay.
"""
import math
import os
import subprocess
import sys
import time

# Nếu chạy trên Host Pi không có rclpy, tự động chuyển tiếp vào Docker agv_ros_lidar
try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path as PathMessage
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    IN_ROS_ENV = True
except ImportError:
    IN_ROS_ENV = False


def check_docker_running():
    try:
        out = subprocess.check_output(
            ["docker", "ps", "--filter", "name=agv_ros_lidar", "--format", "{{.Names}}"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return "agv_ros_lidar" in out
    except Exception:
        return False


def print_help():
    print("Sử dụng: check_loop_drift.py [-h]")
    print("\nĐo sai số trôi dạt khép vòng bản đồ SLAM (Loop Closure Drift).")
    print("Cần chạy song song khi 'make terminal' đang hoạt động.")
    sys.exit(0)


def run_inside_docker():
    if "-h" in sys.argv or "--help" in sys.argv:
        print_help()
    if not check_docker_running():
        print("❌ Lỗi: Container 'agv_ros_lidar' chưa chạy!", file=sys.stderr)
        print("👉 Vui lòng mở 1 terminal khác và chạy 'make terminal' trước, sau đó chạy lại script này.", file=sys.stderr)
        sys.exit(1)

    script_path = os.path.abspath(__file__)
    script_name = os.path.basename(script_path)
    subprocess.run(["docker", "cp", script_path, f"agv_ros_lidar:/tmp/{script_name}"], check=True, stdout=subprocess.DEVNULL)

    args_str = " ".join(f"'{a}'" for a in sys.argv[1:])
    it_flag = "-it" if sys.stdin.isatty() else "-i"
    cmd = [
        "docker", "exec", it_flag, "agv_ros_lidar",
        "bash", "-c",
        f"source /opt/ros/humble/setup.bash && export ROS_DISCOVERY_SERVER=127.0.0.1:11811 && python3 /tmp/{script_name} {args_str}"
    ]
    res = subprocess.run(cmd)
    sys.exit(res.returncode)


if not IN_ROS_ENV:
    run_inside_docker()


class LoopDriftNode(Node):
    def __init__(self):
        super().__init__('agv_loop_drift_checker')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.path_sub = self.create_subscription(PathMessage, '/path', self._path_cb, qos)
        self.current_poses = []
        self.last_update = time.monotonic()

    def _path_cb(self, msg):
        self.current_poses = msg.poses
        self.last_update = time.monotonic()


def calculate_drift(poses):
    if not poses:
        return None

    # Tính tổng quãng đường tịnh tiến L
    total_distance = 0.0
    for i in range(1, len(poses)):
        p1 = poses[i - 1].pose.position
        p2 = poses[i].pose.position
        segment = math.hypot(p2.x - p1.x, p2.y - p1.y)
        total_distance += segment

    # Tọa độ điểm cuối cùng so với điểm bắt đầu (0, 0)
    end_p = poses[-1].pose.position
    end_q = poses[-1].pose.orientation

    # Chuyển Quaternion sang Yaw
    siny_cosp = 2 * (end_q.w * end_q.z + end_q.x * end_q.y)
    cosy_cosp = 1 - 2 * (end_q.y * end_q.y + end_q.z * end_q.z)
    end_yaw_rad = math.atan2(siny_cosp, cosy_cosp)
    end_yaw_deg = math.degrees(end_yaw_rad)

    # Độ trôi tọa độ
    position_drift = math.hypot(end_p.x, end_p.y)
    heading_drift_deg = abs((end_yaw_deg + 180.0) % 360.0 - 180.0)

    # Tỷ lệ trôi theo quãng đường (%)
    drift_rate_pct = (position_drift / max(0.1, total_distance)) * 100.0 if total_distance > 0.1 else 0.0

    return {
        "total_distance_m": total_distance,
        "end_x_m": end_p.x,
        "end_y_m": end_p.y,
        "end_yaw_deg": end_yaw_deg,
        "position_drift_m": position_drift,
        "heading_drift_deg": heading_drift_deg,
        "drift_rate_pct": drift_rate_pct,
    }


def main():
    print("=" * 65)
    print("       ĐO SAI SỐ TRÔI DẠT KHÉP VÒNG BẢN ĐỒ SLAM (LOOP CLOSURE)")
    print("=" * 65)
    print("📋 HƯỚNG DẪN THỰC HIỆN:")
    print("  1. Dán băng dính đánh dấu vạch đỗ xuất phát của xe trên sàn.")
    print("  2. Nhấn ENTER bên dưới để bắt đầu đo.")
    print("  3. Lái xe chạy 1 vòng (quanh phòng hoặc hành lang, > 10m).")
    print("  4. Lái xe quay về đỗ CHÍNH XÁC tại vạch xuất phát ban đầu.")
    print("  5. Nhấn ENTER lần nữa để tính sai số trôi dạt.")
    print("=" * 65)

    input("👉 Nhấn ENTER khi xe đã ở vạch xuất phát để BẮT ĐẦU: ")

    rclpy.init()
    node = LoopDriftNode()

    # Chờ nhận path đầu tiên
    print("⏳ Đang kết nối tới topic /path...", end="", flush=True)
    for _ in range(50):
        rclpy.spin_once(node, timeout_sec=0.1)
        if node.current_poses:
            break
    print(" Đã kết nối!")

    start_idx = len(node.current_poses)
    print("\n🚗 XE ĐANG TRONG QUÁ TRÌNH CHẠY...")
    print("👉 Hãy điều khiển xe chạy 1 vòng quanh phòng và quay lại đúng vạch ban đầu.")
    print("👉 Sau khi đỗ xe đúng vạch, quay lại đây và nhấn ENTER để xem kết quả!\n")

    try:
        # Trong lúc chờ người dùng lái, vẫn quay rclpy nền để hứng path
        while True:
            import select
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            rclpy.spin_once(node, timeout_sec=0.05)
            if r:
                sys.stdin.readline()
                break
    except KeyboardInterrupt:
        print("\n⚠️ Đã hủy bỏ đo.")
        rclpy.shutdown()
        return

    # Lấy các điểm trong suốt quá trình chạy từ lúc bấm start
    poses = node.current_poses[max(0, start_idx - 1):] if node.current_poses else []
    if not poses and node.current_poses:
        poses = node.current_poses

    stats = calculate_drift(poses)
    rclpy.shutdown()

    if not stats:
        print("❌ Không thu thập được dữ liệu đường đi /path. Xe có di chuyển không?")
        return

    # Đánh giá chất lượng SLAM
    rate = stats["drift_rate_pct"]
    drift_cm = stats["position_drift_m"] * 100.0

    if rate < 1.0 and drift_cm < 10.0:
        rating = "🟢 XUẤT SẮC (Drift < 1.0%, độ khép vòng rất chuẩn xác)"
    elif rate < 2.0 and drift_cm < 20.0:
        rating = "🟡 TỐT (Đạt chuẩn công nghiệp xe tự hành AGV)"
    elif rate < 4.0:
        rating = "🟠 TRUNG BÌNH (Có trôi dạt nhẹ ở khúc cua hoặc bề mặt trơn)"
    else:
        rating = "🔴 KÉM (Drift lớn, cần tinh chỉnh tốc độ hoặc kiểm tra odometry)"

    print("=" * 65)
    print("                   KẾT QUẢ SAI SỐ KHÉP VÒNG SLAM")
    print("=" * 65)
    print(f"• Tổng quãng đường xe đã chạy  : {stats['total_distance_m']:.2f} m")
    print(f"• Tọa độ điểm kết thúc trên map : X = {stats['end_x_m']:+.3f} m, Y = {stats['end_y_m']:+.3f} m")
    print(f"• Góc xoay kết thúc (Yaw)       : {stats['end_yaw_deg']:+.2f}°")
    print("-" * 65)
    print(f"• SAI SỐ LỆCH ĐIỂM ĐỖ (Drift)  : {drift_cm:.1f} cm ({stats['position_drift_m']:.3f} m)")
    print(f"• SAI SỐ GÓC XOAY (Heading Err): {stats['heading_drift_deg']:.2f}°")
    print(f"• TỶ LỆ TRÔI THEO QUÃNG ĐƯỜNG  : {stats['drift_rate_pct']:.2f} % (Drift / Quãng đường)")
    print("-" * 65)
    print(f"• ĐÁNH GIÁ CHẤT LƯỢNG SLAM      : {rating}")
    print("=" * 65)


if __name__ == "__main__":
    main()
