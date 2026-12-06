#!/usr/bin/env python3
"""
mobile_webapp/server.py
=======================
WebApp server điều khiển xe robot bằng Joystick trên điện thoại:
  - Chỉnh tốc độ tiến (m/s) & tốc độ góc (rad/s)
  - Chuyển đổi thuật toán định vị thời gian thực: CNN-EKF / EKF / LSE
  - Checkbox bật/tắt lưu dữ liệu CSV vào thư mục mobile_webapp/logs/

Cách chạy:
  - Trên Raspberry Pi (xe thật):  python3 server.py
  - Giả lập không cần phần cứng:  python3 server.py --sim
"""

import argparse
import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue, Empty
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np

WEBAPP_DIR = Path(__file__).resolve().parent
FORPI_DIR = WEBAPP_DIR.parent
if str(FORPI_DIR) not in sys.path:
    sys.path.insert(0, str(FORPI_DIR))

from uwb_common import (
    load_anchor_setup,
    auto_detect_ports,
    resolve_file,
    RobotReader,
    CirReader,
    TinyCNNNumpyEngine,
    DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_BAUD,
    N_CIR,
    N_META_FIELDS,
    normalize_yaw_deg,
)
from realtime_cnnekf import RealtimeCNNEKFTracker
from realtime_ekf import RealtimeBaselineEKFTracker


HTML_PATH = WEBAPP_DIR / "index.html"
LOGS_DIR = WEBAPP_DIR / "logs"
VALID_ALGOS = ("CNN-EKF", "EKF", "LSE")


class CsvLogger:
    """Quản lý ghi file CSV bật/tắt động từ WebApp."""

    HEADER = [
        "timestamp",
        "elapsed_s",
        "algo",
        "x_mm",
        "y_mm",
        "x_m",
        "y_m",
        "cnnekf_x",
        "cnnekf_y",
        "ekf_x",
        "ekf_y",
        "lse_x",
        "lse_y",
        "v_ms",
        "yaw_deg",
    ]

    def __init__(self, logs_dir: Path):
        self.logs_dir = logs_dir
        self.lock = threading.Lock()
        self.enabled = False
        self.file = None
        self.writer = None
        self.filename = None
        self.start_time = None

    def set_enabled(self, enable: bool):
        with self.lock:
            enable = bool(enable)
            if enable == self.enabled:
                return
            if enable:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.filename = f"teleop_{ts_str}.csv"
                path = self.logs_dir / self.filename
                self.file = open(path, "w", newline="", encoding="utf-8")
                self.writer = csv.writer(self.file)
                self.writer.writerow(self.HEADER)
                self.file.flush()
                self.start_time = time.time()
                self.enabled = True
                print(f"[+] Bắt đầu lưu CSV: {path}")
            else:
                self._close_locked()

    def _close_locked(self):
        if self.file is not None:
            try:
                self.file.flush()
                self.file.close()
            except Exception:
                pass
            print(f"[*] Đã dừng lưu CSV: {self.filename}")
        self.file = None
        self.writer = None
        self.filename = None
        self.start_time = None
        self.enabled = False

    def close(self):
        with self.lock:
            self._close_locked()

    def write_row(self, algo: str, x: float, y: float, cnn_pos, ekf_pos, lse_pos, v: float, yaw: float):
        with self.lock:
            if not self.enabled or self.writer is None:
                return
            now = time.time()
            elapsed = now - (self.start_time or now)
            cx, cy = (cnn_pos[0], cnn_pos[1]) if cnn_pos is not None else (x, y)
            ex, ey = (ekf_pos[0], ekf_pos[1]) if ekf_pos is not None else (x, y)
            lx, ly = (lse_pos[0], lse_pos[1]) if lse_pos is not None else (x, y)
            self.writer.writerow([
                f"{now:.4f}",
                f"{elapsed:.3f}",
                algo,
                f"{x:.2f}",
                f"{y:.2f}",
                f"{x / 1000.0:.4f}",
                f"{y / 1000.0:.4f}",
                f"{cx:.2f}",
                f"{cy:.2f}",
                f"{ex:.2f}",
                f"{ey:.2f}",
                f"{lx:.2f}",
                f"{ly:.2f}",
                f"{v:.3f}",
                f"{yaw:.2f}",
            ])
            self.file.flush()


class TeleopState:
    """Trạng thái dùng chung giữa HTTP server, luồng điều khiển 25Hz và luồng định vị."""

    def __init__(self, anchors: dict, csv_logger: CsvLogger, sim_mode: bool = False, algo: str = "CNN-EKF"):
        self.lock = threading.Lock()
        self.anchors = {k: [float(v[0]), float(v[1])] for k, v in anchors.items()}
        self.csv_logger = csv_logger
        self.sim_mode = sim_mode
        self.algo = algo if algo in VALID_ALGOS else "CNN-EKF"

        pts = np.array(list(anchors.values()), dtype=np.float64)
        center = np.mean(pts, axis=0) if len(pts) > 0 else np.array([0.0, 0.0])
        self.x = float(center[0])
        self.y = float(center[1])
        self.yaw = 0.0
        self.v = 0.0
        self.status = "SIMULATION" if sim_mode else "Đang chờ UWB..."
        self.robot_connected = False

        self.cmd_linear = 0.0
        self.cmd_angular = 0.0
        self.cmd_expires = 0.0

    def set_cmd(self, linear: float, angular: float, lease_sec: float = 0.45):
        with self.lock:
            self.cmd_linear = float(np.clip(linear, -0.8, 0.8))
            self.cmd_angular = float(np.clip(angular, -2.5, 2.5))
            self.cmd_expires = time.monotonic() + lease_sec

    def clear_cmd(self):
        with self.lock:
            self.cmd_linear = 0.0
            self.cmd_angular = 0.0
            self.cmd_expires = 0.0

    def get_active_cmd(self):
        now = time.monotonic()
        with self.lock:
            if now < self.cmd_expires:
                return self.cmd_linear, self.cmd_angular
            return 0.0, 0.0

    def set_algo(self, algo: str):
        if algo in VALID_ALGOS:
            with self.lock:
                self.algo = algo

    def get_algo(self) -> str:
        with self.lock:
            return self.algo

    def update_pose(self, x: float, y: float, yaw: float, v: float, status: str = None):
        with self.lock:
            self.x = float(x)
            self.y = float(y)
            self.yaw = float(yaw)
            self.v = float(v)
            if status is not None:
                self.status = status

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "x": round(self.x, 1),
                "y": round(self.y, 1),
                "yaw": round(self.yaw, 1),
                "v": round(self.v, 3),
                "algo": self.algo,
                "save_csv": self.csv_logger.enabled,
                "csv_file": self.csv_logger.filename,
                "mode": "SIM" if self.sim_mode else "REAL",
                "robot_connected": self.robot_connected,
                "status": self.status,
                "anchors": self.anchors,
            }


def make_handler(state: TeleopState, robot_reader):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                try:
                    html = HTML_PATH.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/api/telemetry":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while True:
                        data = json.dumps(state.snapshot())
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"

            if self.path == "/api/cmd":
                try:
                    data = json.loads(raw.decode("utf-8"))
                    state.set_cmd(float(data.get("linear", 0.0)), float(data.get("angular", 0.0)))
                    self._send_json(200, {"ok": True})
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return

            if self.path == "/api/config":
                try:
                    data = json.loads(raw.decode("utf-8"))
                    if "algo" in data:
                        state.set_algo(str(data["algo"]))
                    if "save_csv" in data:
                        state.csv_logger.set_enabled(bool(data["save_csv"]))
                    self._send_json(200, {"ok": True, "algo": state.get_algo(), "save_csv": state.csv_logger.enabled})
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return

            if self.path == "/api/stop":
                state.clear_cmd()
                if robot_reader and robot_reader.connected:
                    robot_reader.send_stop()
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/reset_yaw":
                if state.sim_mode:
                    with state.lock:
                        state.yaw = 0.0
                elif robot_reader:
                    robot_reader.reset_yaw_zero()
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": "Not found"})

    return Handler


def control_loop(state: TeleopState, robot_reader, stop_event: threading.Event):
    """Luồng 25 Hz gửi lệnh điều khiển xuống xe (hoặc cập nhật mô phỏng)."""
    dt = 0.04
    last_sim_csv = 0.0
    while not stop_event.is_set():
        t0 = time.monotonic()
        lin, ang = state.get_active_cmd()

        if state.sim_mode:
            with state.lock:
                state.yaw = normalize_yaw_deg(state.yaw + np.degrees(ang) * dt)
                rad = np.radians(state.yaw)
                state.x += (lin * 1000.0) * np.cos(rad) * dt
                state.y += (lin * 1000.0) * np.sin(rad) * dt
                state.v = lin
                sx, sy, syaw, sv, salgo = state.x, state.y, state.yaw, state.v, state.algo
            if state.csv_logger.enabled and (t0 - last_sim_csv >= 0.1):
                last_sim_csv = t0
                pos = (sx, sy)
                state.csv_logger.write_row(salgo, sx, sy, pos, pos, pos, sv, syaw)
        else:
            if robot_reader:
                with state.lock:
                    state.robot_connected = bool(robot_reader.connected)
                if robot_reader.connected:
                    robot_reader.send_velocity(lin, ang)

        elapsed = time.monotonic() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)


def uwb_localization_loop(
    state: TeleopState,
    anchors: dict,
    cir_queue: Queue,
    robot_reader,
    ai_engine,
    cnn_tracker: RealtimeCNNEKFTracker,
    ekf_tracker: RealtimeBaselineEKFTracker,
    stop_event: threading.Event,
    udp_host: str = None,
    udp_port: int = 9876,
):
    """Đọc UWB CIR và chạy song song CNN-EKF, EKF, LSE để chuyển thuật toán tức thì."""
    curr_cycle_ranges = {}
    curr_cycle_biases = {}
    curr_cycle_plos = {}
    anchors_in_cycle = set()
    last_udp = 0.0
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if udp_host else None

    while not stop_event.is_set():
        cur_v, cur_deg = 0.0, 0.0
        if robot_reader:
            cur_v, cur_deg, _ = robot_reader.get_latest()

        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
            while cir_queue.qsize() > 8:
                try:
                    recv_time, raw_line = cir_queue.get_nowait()
                except Empty:
                    break
        except Empty:
            with state.lock:
                state.yaw = float(cur_deg)
                state.v = float(cur_v)
            continue

        clean_line = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean_line.split(",") if p.strip()]
        if len(parts) != N_META_FIELDS + N_CIR:
            continue

        raw_aid = parts[0].strip().lower()
        m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
        if not m:
            continue
        aid = m.group(1)
        if aid not in anchors:
            continue

        try:
            rng_raw = float(parts[1])
            if not (100.0 <= rng_raw <= 30000.0):
                continue
            fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
            std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
            cir_vals = []
            for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                clean_hex = x.rstrip("|").strip()
                if len(clean_hex) > 4:
                    raise ValueError
                val = int(clean_hex, 16)
                if not (0 <= val <= 65535):
                    raise ValueError
                cir_vals.append(float(val))
            if len(cir_vals) != N_CIR:
                continue
        except (ValueError, TypeError):
            continue

        phy_vec = [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw]
        feat_57d = np.array(cir_vals[:N_CIR] + phy_vec, dtype=np.float32)

        bias_hat, probs = ai_engine.predict(feat_57d)
        if not np.isfinite(bias_hat):
            bias_hat = 0.0
        bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))

        if probs is not None:
            p_los = float(probs[0])
        else:
            z_bias = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
            p_los = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))

        curr_cycle_ranges[aid] = rng_raw
        curr_cycle_biases[aid] = bias_hat
        curr_cycle_plos[aid] = p_los
        anchors_in_cycle.add(aid)

        if len(anchors_in_cycle) >= len(anchors):
            pos_cnn, pos_lse_cnn, _ = cnn_tracker.process_cycle(
                cycle_t=recv_time,
                v=cur_v,
                deg=cur_deg,
                cycle_ranges_3d=curr_cycle_ranges,
                cycle_biases=curr_cycle_biases,
                cycle_plos=curr_cycle_plos,
            )
            pos_ekf, pos_lse_ekf, _ = ekf_tracker.process_cycle(
                cycle_t=recv_time,
                v=cur_v,
                deg=cur_deg,
                cycle_ranges_3d=curr_cycle_ranges,
            )
            anchors_in_cycle.clear()

            pos_lse = pos_lse_ekf if pos_lse_ekf is not None else (pos_lse_cnn if pos_lse_cnn is not None else pos_cnn)
            algo = state.get_algo()
            if algo == "EKF":
                chosen = pos_ekf
            elif algo == "LSE":
                chosen = pos_lse
            else:
                chosen = pos_cnn

            state.update_pose(chosen[0], chosen[1], cur_deg, cur_v, status="LIVE")
            state.csv_logger.write_row(algo, chosen[0], chosen[1], pos_cnn, pos_ekf, pos_lse, cur_v, cur_deg)

            if udp_sock and (time.time() - last_udp >= 0.2):
                last_udp = time.time()
                payload = {
                    "t": last_udp,
                    "x": float(chosen[0]),
                    "y": float(chosen[1]),
                    "lse_x": float(pos_lse[0]),
                    "lse_y": float(pos_lse[1]),
                    "v": float(cur_v),
                    "yaw": float(cur_deg),
                    "nav_status": f"MOBILE_{algo}",
                }
                try:
                    udp_sock.sendto(json.dumps(payload).encode("utf-8"), (udp_host, udp_port))
                except Exception:
                    pass


def get_local_ips():
    ips = []
    for cmd in (["tailscale", "ip", "-4"], ["ip", "-4", "-o", "addr", "show"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=1.5)
            for token in out.split():
                ip = token.split("/")[0]
                parts = ip.split(".")
                if (
                    len(parts) == 4
                    and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
                    and not ip.startswith("127.")
                    and not ip.endswith(".255")
                    and ip not in ips
                ):
                    ips.append(ip)
        except Exception:
            pass
    if not ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            if ip not in ips:
                ips.append(ip)
        except Exception:
            pass
    return ips or ["127.0.0.1"]


def main():
    parser = argparse.ArgumentParser(description="Mobile WebApp Teleop + Multi-Algo UWB + CSV")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host lắng nghe (mặc định 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Cổng WebApp (mặc định 8080)")
    parser.add_argument("--sim", action="store_true", help="Chạy chế độ giả lập không cần phần cứng")
    parser.add_argument("--algo", type=str, default="CNN-EKF", choices=VALID_ALGOS, help="Thuật toán mặc định")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File tọa độ UWB Anchors")
    parser.add_argument("--model", type=str, default="fgo_ekf_weights_numpy.npz", help="File trọng số Tiny 1D-CNN (.npz)")
    parser.add_argument("--cir-port", type=str, default=None, help="Cổng Serial DWM1001 CIR")
    parser.add_argument("--robot-port", type=str, default=None, help="Cổng Serial STM32 Robot")
    parser.add_argument("--ui-telemetry-host", type=str, default=None, help="IP PC nhận UDP telemetry (tùy chọn)")
    parser.add_argument("--ui-telemetry-port", type=int, default=9876, help="Port UDP telemetry")
    args = parser.parse_args()

    anchors = load_anchor_setup(args.setup)
    csv_logger = CsvLogger(LOGS_DIR)
    state = TeleopState(anchors, csv_logger=csv_logger, sim_mode=args.sim, algo=args.algo)
    stop_event = threading.Event()

    robot_reader = None

    if not args.sim:
        cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)
        if robot_port:
            robot_reader = RobotReader(robot_port, DEFAULT_ROBOT_BAUD, stop_event)
            robot_reader.start()
            print(f"[*] Kết nối Robot STM32: {robot_port}")
        else:
            print("[!] Không tìm thấy cổng Robot STM32.")

        if cir_port:
            cir_queue = Queue(maxsize=128)
            cir_reader = CirReader(cir_port, DEFAULT_CIR_BAUD, cir_queue, stop_event)
            cir_reader.start()
            print(f"[*] Kết nối UWB CIR: {cir_port}")

            model_path = resolve_file(args.model)
            ai_engine = TinyCNNNumpyEngine(str(model_path))
            cnn_tracker = RealtimeCNNEKFTracker(anchors)
            ekf_tracker = RealtimeBaselineEKFTracker(anchors)
            t_uwb = threading.Thread(
                target=uwb_localization_loop,
                args=(state, anchors, cir_queue, robot_reader, ai_engine, cnn_tracker, ekf_tracker, stop_event),
                kwargs={"udp_host": args.ui_telemetry_host, "udp_port": args.ui_telemetry_port},
                daemon=True,
            )
            t_uwb.start()
        else:
            print("[!] Không tìm thấy cổng UWB CIR (vẫn điều khiển xe bình thường).")

    t_ctrl = threading.Thread(
        target=control_loop,
        args=(state, robot_reader, stop_event),
        daemon=True,
    )
    t_ctrl.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, robot_reader))

    def shutdown_handler(signum, frame):
        print("\n[*] Đang dừng xe và tắt server...")
        state.clear_cmd()
        if robot_reader and robot_reader.connected:
            robot_reader.send_stop()
        csv_logger.close()
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    ips = get_local_ips()
    print("=" * 58)
    print("📱 MOBILE TELEOP WEBAPP ĐÃ SẴN SÀNG!")
    for ip in ips:
        parts = ip.split(".")
        is_tailscale = len(parts) == 4 and parts[0] == "100" and 64 <= int(parts[1]) <= 127
        tag = " (Tailscale)" if is_tailscale else " (LAN/Wi-Fi)"
        print(f"   👉 Mở trên điện thoại{tag}: http://{ip}:{args.port}")
    print(f"   👉 Mở trên máy này:               http://127.0.0.1:{args.port}")
    print("   (Nhấn Ctrl+C để dừng)")
    print("=" * 58)

    try:
        server.serve_forever()
    finally:
        stop_event.set()
        csv_logger.close()
        if robot_reader and robot_reader.connected:
            robot_reader.send_stop()
        server.server_close()


if __name__ == "__main__":
    main()
