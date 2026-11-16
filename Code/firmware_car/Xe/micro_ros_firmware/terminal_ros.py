#!/usr/bin/env python3
"""Run terminal keyboard driving on Pi and ROS 2 Lidar Map node with FastDDS Discovery Server."""
import argparse
import glob
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import serial_keyboard

ROOT = Path(__file__).resolve().parent
TAILSCALE_IP = "100.76.225.127"
DISCOVERY_PORT = 11811
CONTAINER_NAME = "agv_ros_lidar"


def select_lidar_port(override=None):
    vehicle = {os.path.realpath(path) for path in glob.glob("/dev/serial/by-id/*1a86*")}
    if override:
        if "1a86" in override.lower() or os.path.realpath(override) in vehicle:
            raise ValueError("Cổng đã chọn là UART xe CH340, không phải LiDAR")
        return override
    candidates = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    if not candidates:
        if os.path.exists("/dev/ydlidar") and os.path.realpath("/dev/ydlidar") not in vehicle:
            return "/dev/ydlidar"
        return None
    path = candidates[0]
    if os.path.realpath(path) in vehicle:
        raise ValueError("Cổng CP2102 trỏ nhầm vào UART xe CH340")
    return path


def check_and_clear_port(port):
    if not port or not os.path.exists(port):
        return
    try:
        out = subprocess.check_output(["fuser", port], stderr=subprocess.DEVNULL, text=True).strip()
        for pid in out.split():
            if pid and pid != str(os.getpid()):
                try:
                    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
                    if "terminal_session.py" in cmdline or "serial_keyboard.py" in cmdline:
                        print(f"⚠️ Đang giải phóng cổng {port} khỏi tiến trình cũ (PID {pid})...", flush=True)
                        os.kill(int(pid), signal.SIGTERM)
                        time.sleep(0.5)
                except Exception:
                    pass
    except Exception:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar-port", help="CP2102 LiDAR UART")
    options, vehicle_args = parser.parse_known_args(argv)

    lidar_port = select_lidar_port(options.lidar_port)
    if lidar_port:
        check_and_clear_port(lidar_port)
    if not lidar_port or not os.path.exists(lidar_port):
        print("⚠️ Cảnh báo: Không tìm thấy cổng LiDAR CP2102. Chạy chế độ chỉ lái xe không LiDAR.", flush=True)

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def feed_telemetry(event):
        try:
            payload = json.dumps(event).encode("utf-8")
            udp_sock.sendto(payload, ("127.0.0.1", 18765))
        except OSError:
            pass

    # Clean old containers
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Shell script inside container: run FastDDS Discovery Server + ROS 2 Node
    entry_script = f"""
source /opt/ros/humble/setup.bash
fastdds discovery -i 0 -l 0.0.0.0 -p {DISCOVERY_PORT} &
SERVER_PID=$!
sleep 1
export ROS_DISCOVERY_SERVER=127.0.0.1:{DISCOVERY_PORT}
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export AGV_LIDAR_PORT="{lidar_port or ''}"
python3 /opt/agv/lidar_ros_node.py &
NODE_PID=$!

trap "kill -TERM $NODE_PID $SERVER_PID" SIGINT SIGTERM
wait $NODE_PID
"""

    docker_cmd = [
        "docker", "run", "-d",
        "--name", CONTAINER_NAME,
        "--net=host",
        "--privileged",
        "-v", "/dev:/dev",
        "-v", f"{ROOT}:/opt/agv:ro",
        "agv-rviz:humble",
        "bash", "-c", entry_script
    ]

    print("🚀 Đang khởi động FastDDS Discovery Server và ROS 2 Lidar Map...", flush=True)
    res = subprocess.run(docker_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"❌ Lỗi khởi động container ROS: {res.stderr}", file=sys.stderr)

    time.sleep(1.5)
    print("=======================================================================", flush=True)
    print(f"📡 Discovery Server (Tailscale): {TAILSCALE_IP}:{DISCOVERY_PORT}", flush=True)
    print(f"📡 Discovery Server (LAN Wi-Fi): 10.10.127.51:{DISCOVERY_PORT}", flush=True)
    print("📡 ROS 2 Topics: /scan, /map, /tf, /path (TF map->base_link->lidar_link)", flush=True)
    print("🎮 Phím lái xe: ↑/↓/←/→ | Space dừng | Q / Ctrl+C thoát", flush=True)
    print("=======================================================================", flush=True)

    try:
        return serial_keyboard.main(vehicle_args, event_sink=feed_telemetry)
    finally:
        print("\n🛑 Đang dừng xe và tắt ROS 2 Node...", flush=True)
        subprocess.run(["docker", "stop", "-t", "1", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        udp_sock.close()


if __name__ == "__main__":
    raise SystemExit(main())
