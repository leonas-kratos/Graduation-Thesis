#!/usr/bin/env python3
"""Run keyboard driving alongside the read-only browser LiDAR map."""
import argparse
import sys

import serial_keyboard
from lidar_viewer import LidarViewer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar-port", help="CP2102 LiDAR UART; defaults to by-id discovery")
    parser.add_argument("--view-port", type=int, default=8765, help="HTTP viewer port")
    options, vehicle_args = parser.parse_known_args(argv)
    viewer = LidarViewer(options.lidar_port, options.view_port)
    try:
        viewer.start()
        lan_url = getattr(viewer, "lan_url", None)
        lan_link = f" | Trong mạng LAN: {lan_url}" if lan_url else ""
        print(f"Bản đồ LiDAR: {viewer.url}{lan_link} | ↑/↓/←/→ lái xe | Space dừng | Q thoát", flush=True)
        return serial_keyboard.main(vehicle_args, event_sink=viewer.feed_vehicle)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Lỗi khởi chạy terminal/LiDAR: {error}", file=sys.stderr)
        return 1
    finally:
        viewer.stop()


if __name__ == "__main__":
    raise SystemExit(main())
