#!/usr/bin/env python3
"""
Kiểm tra sai số tỷ lệ kích thước bản đồ (Map Scale & Dimension Accuracy).
So sánh chiều dài và chiều rộng của căn phòng trên bản đồ /map với kích thước thực tế đo bằng thước.
"""
import math
import os
import subprocess
import sys
import time

try:
    import rclpy
    from nav_msgs.msg import OccupancyGrid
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
    print("Sử dụng: check_map_scale.py [-h]")
    print("\nKiểm tra sai số tỷ lệ kích thước bản đồ SLAM (Map Scale Error).")
    print("So sánh kích thước phòng trên /map với kích thước thực tế đo bằng thước.")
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


class MapScaleNode(Node):
    def __init__(self):
        super().__init__('agv_map_scale_checker')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self._map_cb, qos)
        self.current_map = None

    def _map_cb(self, msg):
        self.current_map = msg


def analyze_grid_dimensions(grid):
    width = grid.info.width
    height = grid.info.height
    res = grid.info.resolution
    ox = grid.info.origin.position.x
    oy = grid.info.origin.position.y
    data = grid.data

    occupied_x = []
    occupied_y = []

    for row in range(height):
        for col in range(width):
            val = data[row * width + col]
            if val >= 50:  # Ô vật cản / tường
                x = ox + col * res
                y = oy + row * res
                occupied_x.append(x)
                occupied_y.append(y)

    if not occupied_x:
        return None

    min_x, max_x = min(occupied_x), max(occupied_x)
    min_y, max_y = min(occupied_y), max(occupied_y)

    dim_x = max_x - min_x
    dim_y = max_y - min_y

    return {
        "min_x": min_x, "max_x": max_x,
        "min_y": min_y, "max_y": max_y,
        "size_x_m": dim_x,
        "size_y_m": dim_y,
        "resolution_m": res,
        "occupied_cells": len(occupied_x),
    }


def main():
    print("=" * 65)
    print("      KIỂM TRA SAI SỐ TỶ LỆ KÍCH THƯỚC BẢN ĐỒ (MAP SCALE ERROR)")
    print("=" * 65)
    print("⏳ Đang kết nối tới topic /map và đọc kích thước lưới...", flush=True)

    rclpy.init()
    node = MapScaleNode()

    for _ in range(50):
        rclpy.spin_once(node, timeout_sec=0.1)
        if node.current_map is not None:
            break

    if node.current_map is None:
        print("❌ Không nhận được bản đồ từ topic /map. Đã có bản đồ nào được quét chưa?")
        rclpy.shutdown()
        return

    analysis = analyze_grid_dimensions(node.current_map)
    rclpy.shutdown()

    if not analysis:
        print("❌ Bản đồ hiện tại chưa có bức tường nào được xác nhận (occupied cells).")
        return

    map_x = analysis["size_x_m"]
    map_y = analysis["size_y_m"]

    print("=" * 65)
    print(f"📐 KÍCH THƯỚC PHÒNG ĐO TRÊN MAP (Bounding Box):")
    print(f"   • Chiều X trên map: {map_x:.3f} m ({map_x*100:.1f} cm)")
    print(f"   • Chiều Y trên map: {map_y:.3f} m ({map_y*100:.1f} cm)")
    print(f"   • Độ phân giải map: {analysis['resolution_m']*100:.1f} cm/ô")
    print(f"   • Số ô tường      : {analysis['occupied_cells']} ô")
    print("=" * 65)

    print("\n👉 Hãy nhập kích thước thực tế của phòng đo bằng thước dây/laser:")
    try:
        ref_x_str = input(f"Nhập chiều X thực tế (m) [Gợi ý map={map_x:.2f}m]: ").strip()
        ref_x = float(ref_x_str) if ref_x_str else map_x

        ref_y_str = input(f"Nhập chiều Y thực tế (m) [Gợi ý map={map_y:.2f}m]: ").strip()
        ref_y = float(ref_y_str) if ref_y_str else map_y
    except (ValueError, EOFError):
        print("❌ Dữ liệu nhập không hợp lệ.")
        return

    err_x = map_x - ref_x
    err_y = map_y - ref_y
    rel_x = (abs(err_x) / ref_x) * 100.0 if ref_x > 0 else 0.0
    rel_y = (abs(err_y) / ref_y) * 100.0 if ref_y > 0 else 0.0
    avg_rel = (rel_x + rel_y) / 2.0

    if avg_rel <= 1.5:
        rating = "🟢 XUẤT SẮC (Bản đồ tỷ lệ chuẩn xác, sai lệch < 1.5%)"
    elif avg_rel <= 3.0:
        rating = "🟡 TỐT (Độ chính xác cao, đạt tiêu chuẩn điều hướng AGV)"
    elif avg_rel <= 5.0:
        rating = "🟠 TRUNG BÌNH (Có độ lệch nhẹ, kiểm tra lại mép tường)"
    else:
        rating = "🔴 CẦN KIỂM TRA (Kích thước map lệch nhiều so với phòng thực)"

    print("\n" + "=" * 65)
    print("                   KẾT QUẢ ĐỐI CHIẾU KÍCH THƯỚC")
    print("=" * 65)
    print(f"• Chiều X: Map = {map_x:.3f} m | Thực = {ref_x:.3f} m | Lệch = {err_x*100:+.1f} cm ({rel_x:.2f}%)")
    print(f"• Chiều Y: Map = {map_y:.3f} m | Thực = {ref_y:.3f} m | Lệch = {err_y*100:+.1f} cm ({rel_y:.2f}%)")
    print("-" * 65)
    print(f"• Sai số tỷ lệ trung bình : {avg_rel:.2f} %")
    print(f"• Đánh giá                : {rating}")
    print("=" * 65)


if __name__ == "__main__":
    main()
