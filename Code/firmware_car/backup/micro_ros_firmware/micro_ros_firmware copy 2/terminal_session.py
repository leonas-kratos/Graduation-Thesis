#!/usr/bin/env python3
"""Launch terminal driving and its read-only LiDAR dashboard together."""
import argparse
import multiprocessing as mp
import queue
import socket
import sys

from lidar_viewer import run_viewer
import serial_keyboard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--lidar-port")
    parser.add_argument("--view-port", type=int, default=8765)
    options, vehicle_args = parser.parse_known_args(argv)
    if not 0 <= options.view_port <= 65535:
        print("Lỗi: VIEW_PORT phải từ 0 đến 65535", file=sys.stderr)
        return 1
    events = mp.Queue(maxsize=256)
    parent, child = mp.Pipe(duplex=False)
    viewer = mp.Process(target=run_viewer, args=(options.lidar_port, options.view_port, events, child),
                        daemon=True)
    viewer.start()
    child.close()
    try:
        if not parent.poll(5):
            print("Lỗi: trình xem LiDAR không khởi động trong 5 giây", file=sys.stderr)
            return 1
        ready, detail = parent.recv()
        if not ready:
            print(f"Lỗi: không mở được trình xem LiDAR: {detail}", file=sys.stderr)
            return 1
        try:
            address = socket.gethostbyname(socket.gethostname())
        except OSError:
            address = "127.0.0.1"
        if address.startswith("127."):
            address = "127.0.0.1"
        print(f"LiDAR 2D: http://{address}:{detail}/ (trên máy này: http://127.0.0.1:{detail}/)", flush=True)

        def publish(event):
            try:
                events.put_nowait(event)
            except queue.Full:
                try:
                    events.get_nowait()
                    events.put_nowait(event)
                except queue.Empty:
                    pass

        return serial_keyboard.main(vehicle_args, event_sink=publish)
    except (EOFError, OSError) as error:
        print(f"Lỗi: tiến trình LiDAR: {error}", file=sys.stderr)
        return 1
    finally:
        parent.close()
        viewer.terminate()
        viewer.join(timeout=2)
        if viewer.is_alive():
            viewer.kill()
            viewer.join(timeout=2)
        events.close()
        events.join_thread()


if __name__ == "__main__":
    sys.exit(main())
