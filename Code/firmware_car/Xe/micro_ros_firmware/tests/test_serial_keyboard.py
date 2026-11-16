import math
import os
from pathlib import Path
import pty
import select
import subprocess
import sys
import threading
import time
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serial_keyboard as keyboard


def state_line(sequence=0, mode=0, uptime=1000, left=0, right=0):
    return (f"$STATE,BING_SERIAL,1,{sequence},{mode},0,{left:.3f},{right:.3f},1,{uptime},0\r\n").encode()


class StateTests(unittest.TestCase):
    def test_valid_state_and_numeric_limits(self):
        state = keyboard.parse_state(state_line(42, 1, left=.12, right=.12).decode())
        self.assertEqual(state.sequence, 42)
        self.assertEqual(state.mode, 1)
        self.assertEqual(state.left, .12)
        self.assertEqual(state.encoder_mask, 0)
        self.assertIsNone(keyboard.parse_state("$IMU,1,2"))
        self.assertIsNone(keyboard.parse_state("$STATE,OTHER,1,0,0,0,0,0,1,100,0"))
        self.assertEqual(keyboard.parse_state("$STATE,BING_SERIAL,2,0,0,0,0,0,1,100,2").encoder_mask, 2)
        self.assertEqual(keyboard.parse_state("$STATE,BING_SERIAL,1,0,0,0,0,0,1,100,3").encoder_mask, 0)
        self.assertIsNone(keyboard.parse_state("$STATE,BING_SERIAL,3,0,0,0,0,0,1,100,0"))
        for bad in ("nan", "inf", "99", "junk"):
            self.assertIsNone(keyboard.parse_state(f"$STATE,BING_SERIAL,1,0,0,0,{bad},0,1,100,0"))

    def test_telemetry_event_keeps_radians_and_marks_imu_readiness(self):
        state = keyboard.VehicleState(1, 0, 0, 0.1, 0.1, 1, 100, 0)
        event = keyboard.telemetry_event(state, (0.1, 0.1, 90.0, 12.4), 5.0)
        self.assertAlmostEqual(event["yaw"], math.pi / 2)
        self.assertTrue(event["imu_ready"])
        self.assertEqual(event["battery"], 12.4)
        no_imu = keyboard.VehicleState(2, 0, 0, 0.1, 0.1, 0, 150, 0)
        event = keyboard.telemetry_event(no_imu, (0.1, 0.1, 90.0, 12.3), 5.1)
        self.assertIsNone(event["yaw"])
        self.assertFalse(event["imu_ready"])

    def test_arrow_commands_use_donor_protocol(self):
        self.assertEqual(keyboard.encode_command(0, .12), b"CMD,STOP\n")
        self.assertEqual(keyboard.encode_command(1, .12), b"CMD,VEL,0.120,0.000\n")
        self.assertEqual(keyboard.encode_command(2, .12), b"CMD,VEL,-0.120,0.000\n")
        self.assertEqual(keyboard.encode_command(3, .12), b"CMD,VEL,0.000,0.610\n")
        self.assertEqual(keyboard.encode_command(4, .12), b"CMD,VEL,0.000,-0.610\n")
        with self.assertRaises(ValueError):
            keyboard.encode_command(1, 99)


class SerialTests(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = pty.openpty()
        self.port = os.ttyname(self.slave)
        self.vehicle = keyboard.SerialVehicle(self.port)

    def tearDown(self):
        self.vehicle.close()
        os.close(self.master)
        os.close(self.slave)

    def publish(self, line):
        os.write(self.master, line)
        deadline = time.monotonic() + .3
        while time.monotonic() < deadline:
            self.vehicle.poll()
            if self.vehicle.state:
                return
            time.sleep(.005)

    def test_never_write_to_unrecognized_device(self):
        os.write(self.master, b"$IMU,0,0\r\n")
        self.vehicle.poll()
        with self.assertRaises(RuntimeError):
            self.vehicle.send(0, .12)
        self.assertFalse(select.select([self.master], [], [], .03)[0])

    def test_default_drive_command_uses_default_speed(self):
        self.publish(state_line(1))
        self.vehicle.send(1)
        self.assertEqual(os.read(self.master, 100), b'CMD,VEL,0.360,0.000\n')

    def test_split_signature_then_real_uart_write(self):
        os.write(self.master, b"$STATE,BING_")
        self.vehicle.poll()
        self.assertFalse(self.vehicle.validated)
        self.publish(state_line(1)[len(b"$STATE,BING_"):])
        self.assertTrue(self.vehicle.validated)
        self.vehicle.send(1, .12)
        self.assertEqual(os.read(self.master, 100), b"CMD,VEL,0.120,0.000\n")

    def test_stale_feedback_allows_stop_but_blocks_motion(self):
        self.publish(state_line())
        self.vehicle.last_rx = time.monotonic() - 2
        with self.assertRaises(RuntimeError):
            self.vehicle.send(1, .12)
        self.vehicle.send(0, .12)
        self.assertEqual(os.read(self.master, 100), b"CMD,STOP\n")

    def test_encoder_counts_keep_both_wheels_and_connector_independent(self):
        self.publish(state_line())
        os.write(self.master, b"$ENC,4,0,2\r\n$TEL,0.012,0.000,0.00,12.34\r\n")
        time.sleep(.02); self.vehicle.poll()
        self.assertEqual(self.vehicle.encoder_counts, (4, 0, 2))
        self.assertEqual(self.vehicle.encoder_seen_mask, 1)
        self.assertIn("Δxung=+4", keyboard.format_encoder_log(self.vehicle))
        self.assertIn("J8 PA6/PA7", keyboard.format_encoder_log(self.vehicle))
        os.write(self.master, b"$ENC,-2,-3,1\r\n$TEL,-0.024,-0.036,0.00,12.34\r\n")
        time.sleep(.02); self.vehicle.poll()
        self.assertEqual(self.vehicle.encoder_seen_mask, 3)
        self.assertIn("Δxung=-3", keyboard.format_encoder_log(self.vehicle))
        self.assertIn("phải=-0.036", keyboard.format_encoder_log(self.vehicle))
        self.assertIn("12.34 V", keyboard.format_battery_log(self.vehicle))
        self.assertIn("81%", keyboard.format_battery_log(self.vehicle))

    def test_reset_and_uptime_wrap(self):
        self.publish(state_line(uptime=0xffffff00))
        os.write(self.master, state_line(uptime=100))
        time.sleep(.01)
        self.vehicle.poll()  # Legitimate 32-bit clock wrap.
        os.write(self.master, state_line(uptime=5))
        time.sleep(.01)
        with self.assertRaises(RuntimeError):
            self.vehicle.poll()

    def test_oversized_unknown_frame_cannot_supply_signature_suffix(self):
        os.write(self.master, b"x"*1024 + state_line())
        time.sleep(.01)
        self.vehicle.poll()
        self.assertFalse(self.vehicle.validated)
        self.publish(state_line())
        self.assertTrue(self.vehicle.validated)


class EndToEndTests(unittest.TestCase):
    def test_interactive_arrows_release_space_and_quit(self):
        master, slave = pty.openpty()
        keys_master, keys_slave = pty.openpty()
        port = os.ttyname(slave)
        done = threading.Event()
        received = []
        errors = []
        def firmware():
            sequence, mode, lv, av = 0, 0, 0.0, 0.0
            pending = b""
            start = time.monotonic()
            next_tx = start
            try:
                while not done.is_set():
                    if select.select([master], [], [], .01)[0]:
                        pending += os.read(master, 1024)
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            received.append(line)
                            sequence += 1
                            if line == b"CMD,STOP":
                                mode, lv, av = 0, 0, 0
                            elif line.startswith(b"CMD,VEL,"):
                                _, _, lv, av = line.decode().split(",")
                                lv, av = float(lv), float(av)
                                mode = (1 if lv > 0 else 2) if lv else (3 if av > 0 else 4)
                    now = time.monotonic()
                    if now >= next_tx:
                        uptime = int((now-start)*1000)+1000
                        os.write(master, state_line(sequence, mode, uptime, lv, lv))
                        os.write(master, b"$TEL,0.000,0.000,0.00,12.34\r\n")
                        next_tx = now+.03
            except OSError as error:
                if not done.is_set():
                    errors.append(error)
        worker = threading.Thread(target=firmware, daemon=True)
        process = None
        worker.start()
        def wait_for(predicate, timeout=3):
            deadline = time.monotonic()+timeout
            while time.monotonic()<deadline:
                if predicate():
                    return
                time.sleep(.01)
            self.fail("Client không phát lệnh mong đợi")
        try:
            process = subprocess.Popen([sys.executable, str(Path(keyboard.__file__)), "--port", port],
                stdin=keys_slave, stdout=keys_slave, stderr=keys_slave)
            output = b""
            deadline = time.monotonic()+3
            while b"Gi" not in output and time.monotonic()<deadline:
                if select.select([keys_master],[],[],.1)[0]:
                    output += os.read(keys_master,4096)
            self.assertIn("Giữ phím".encode(), output)
            time.sleep(.1)
            while select.select([keys_master], [], [], 0)[0]:
                os.read(keys_master, 4096)
            idle = b""
            deadline = time.monotonic()+1.1
            while time.monotonic()<deadline:
                if select.select([keys_master],[],[],.05)[0]: idle += os.read(keys_master,4096)
            self.assertIn(b"[ENCODER]", idle)
            self.assertIn(b"[IMU]", idle)
            self.assertNotIn("[ĐIỀU KHIỂN]".encode(), idle)
            for arrow, expected in [(b"\x1b[A",b"CMD,VEL,0.360,0.000"),
                (b"\x1b[B",b"CMD,VEL,-0.360,0.000"),
                (b"\x1b[D",b"CMD,VEL,0.000,0.610"),
                (b"\x1b[C",b"CMD,VEL,0.000,-0.610")]:
                start_index=len(received)
                os.write(keys_master, arrow)
                wait_for(lambda: expected in received[start_index:])
                printed = b""
                deadline = time.monotonic() + .3
                while b"[IMU]" not in printed and time.monotonic() < deadline:
                    if select.select([keys_master], [], [], .02)[0]:
                        printed += os.read(keys_master, 4096)
                self.assertIn(b"[ENCODER]", printed)
                self.assertIn(b"[IMU]", printed)
            
            start_index=len(received)
            wait_for(lambda: b"CMD,STOP" in received[start_index:], timeout=1.5)
            os.write(keys_master,b"\x1b[A")
            start_index=len(received)
            wait_for(lambda: b"CMD,VEL,0.360,0.000" in received[start_index:])
            start_index=len(received)
            os.write(keys_master,b" ")
            wait_for(lambda: b"CMD,STOP" in received[start_index:], timeout=.3)
            printed = b""
            deadline = time.monotonic() + .3
            while b"[IMU]" not in printed and time.monotonic() < deadline:
                if select.select([keys_master], [], [], .02)[0]:
                    printed += os.read(keys_master, 4096)
            self.assertIn("DỪNG".encode(), printed)
            self.assertIn(b"[ENCODER]", printed)
            self.assertIn(b"[IMU]", printed)
            os.write(keys_master,b"q")
            self.assertEqual(process.wait(timeout=2),0)
            self.assertEqual(received[-1],b"CMD,STOP")
            self.assertFalse(errors)
        finally:
            done.set()
            worker.join(timeout=1)
            if process and process.poll() is None:
                process.kill()
                process.wait(timeout=2)
            for fd in (master,slave,keys_master,keys_slave):
                os.close(fd)


if __name__ == "__main__":
    unittest.main()
