import http.client
import json
import multiprocessing as mp
import os
from pathlib import Path
import pty
import re
import select
import socket
import subprocess
import sys
import threading
import time
import unittest

from test_lidar_packets import packet
from test_serial_keyboard import state_line
from lidar_viewer import run_viewer

ROOT = Path(__file__).resolve().parents[1]


class SessionTests(unittest.TestCase):
    def test_viewer_keeps_page_when_lidar_is_absent(self):
        events = mp.Queue()
        parent, child = mp.Pipe(duplex=False)
        process = mp.Process(target=run_viewer, args=("/dev/no-such-lidar", 0, events, child))
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(3))
            ready, port = parent.recv()
            self.assertTrue(ready)
            connection = http.client.HTTPConnection("127.0.0.1", port)
            connection.request("GET", "/api/state")
            state = json.loads(connection.getresponse().read())
            connection.close()
            self.assertEqual(state["lidar_status"], "disconnected")
        finally:
            parent.close()
            process.terminate(); process.join(timeout=2)
            events.close(); events.join_thread()

    def test_busy_http_port_fails_before_vehicle_connection(self):
        with socket.socket() as occupied:
            occupied.bind(("0.0.0.0", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            result = subprocess.run([sys.executable, str(ROOT / "terminal_session.py"),
                                     "--view-port", str(port), "--port", "/dev/no-such-car"],
                                    cwd=ROOT, capture_output=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("trình xem LiDAR".encode(), result.stderr)
        self.assertNotIn("xe UART".encode(), result.stderr)

    def test_make_terminal_shows_scan_path_and_stops_on_q(self):
        car_master, car_slave = pty.openpty()
        lidar_master, lidar_slave = pty.openpty()
        keys_master, keys_slave = pty.openpty()
        stop = threading.Event()
        commands = []

        def car():
            sequence, left = 0, 0
            pending = b""
            start = time.monotonic()
            while not stop.is_set():
                if select.select([car_master], [], [], .01)[0]:
                    try:
                        pending += os.read(car_master, 1024)
                    except OSError:
                        break
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        commands.append(line)
                        sequence += 1
                        left = .3 if line.startswith(b"CMD,VEL,0.120") else 0
                now = time.monotonic()
                try:
                    os.write(car_master, state_line(sequence, 1 if left else 0,
                                                   int((now-start)*1000)+1000, left, left))
                    os.write(car_master, b"$TEL,0,0,0,12.5\r\n")
                except OSError:
                    break
                time.sleep(.04)

        def lidar():
            while not stop.is_set():
                try:
                    os.write(lidar_master, packet([4000, 8000], ct=1))
                    os.write(lidar_master, packet([4000], ct=0))
                except OSError:
                    break
                time.sleep(.04)

        threads = [threading.Thread(target=car, daemon=True), threading.Thread(target=lidar, daemon=True)]
        for thread in threads: thread.start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        process = None
        try:
            process = subprocess.Popen(["make", "terminal", "PORT="+os.ttyname(car_slave),
                                        "LIDAR_PORT="+os.ttyname(lidar_slave), "VIEW_PORT="+str(port)],
                                       cwd=ROOT, stdin=keys_slave, stdout=keys_slave, stderr=keys_slave)
            output = b""
            deadline = time.monotonic()+5
            while b"Gi" not in output and time.monotonic()<deadline:
                if select.select([keys_master], [], [], .1)[0]:
                    output += os.read(keys_master, 4096)
            self.assertIn(f":{port}".encode(), output)
            self.assertIn("Giữ phím".encode(), output)
            time.sleep(.1)
            os.write(keys_master, b"\x1b[A")
            state = None
            deadline = time.monotonic()+3
            while time.monotonic()<deadline:
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                connection.request("GET", "/api/state")
                state = json.loads(connection.getresponse().read())
                connection.close()
                if state["scan"] and state["pose"]["x"] > 0:
                    break
                time.sleep(.05)
            self.assertTrue(state["scan"])
            self.assertGreater(state["pose"]["x"], 0, (state, commands[-12:]))
            self.assertEqual(state["battery"], 12.5)
            os.write(keys_master, b"q")
            self.assertEqual(process.wait(timeout=3), 0)
            self.assertEqual(commands[-1], b"CMD,STOP")
            with self.assertRaises(OSError):
                connection = socket.create_connection(("127.0.0.1", port), .3)
                connection.close()
        finally:
            stop.set()
            if process and process.poll() is None:
                process.kill(); process.wait()
            for thread in threads: thread.join(timeout=1)
            for fd in (car_master,car_slave,lidar_master,lidar_slave,keys_master,keys_slave):
                os.close(fd)


if __name__ == "__main__":
    unittest.main()
