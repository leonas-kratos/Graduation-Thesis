#!/usr/bin/env python3
import argparse
import glob
import json
import os
import queue
import select
import sys
import termios
import threading
import tty
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional

import serial

try:
    import tkinter as tk
except Exception:
    tk = None


def read_key_blocking() -> str:
    ch1 = sys.stdin.read(1)
    if ch1 != "\x1b":
        return ch1
    ch2 = sys.stdin.read(1)
    if ch2 != "[":
        return ch1
    ch3 = sys.stdin.read(1)
    return f"\x1b[{ch3}"


def open_serial(port: str, baud: int) -> Optional[serial.Serial]:
    try:
        ser = serial.Serial(port, baud, timeout=0.02)
        print(f"\n[INFO] Connected: {port}")
        return ser
    except Exception as e:
        print(f"\n[WARN] Serial connect failed: {e}")
        return None


def pick_default_port() -> Optional[str]:
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))

    # Highest priority: STM32/Bluepill CDC device names.
    for p in by_id:
        low = p.lower()
        if ("stmicro" in low or "bluepill" in low) and "segger" not in low:
            return p

    # Next: CH340 / STM32 board (by-id format).
    for p in by_id:
        low = p.lower()
        if ("1a86" in low or "ch340" in low) and "segger" not in low and "cp2102" not in low:
            return p

    # Next: any non-SEGGER, non-LiDAR USB serial by-id entry.
    for p in by_id:
        low = p.lower()
        if "segger" not in low and "cp2102" not in low:
            return p

    # Fallbacks when by-id is unavailable.
    if os.path.exists("/dev/stm32"):
        return "/dev/stm32"
    acm = sorted(glob.glob("/dev/ttyACM*"))
    usb = sorted(glob.glob("/dev/ttyUSB*"))
    if acm:
        return acm[0]
    if usb:
        return usb[0]
    return None


def parse_tel_line(line: str) -> Optional[Dict[str, str]]:
    line = line.strip()
    if not line.startswith("TEL,"):
        return None
    fields: Dict[str, str] = {}
    for part in line[4:].split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        fields[key.strip()] = value.strip()
    return fields


class TelemetryWindow:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("STM32 Telemetry")
        self.root.geometry("500x360")
        self.root.configure(bg="#111111")
        self.labels: Dict[str, tk.Label] = {}
        self.queue: "queue.Queue[Optional[Dict[str, str]]]" = queue.Queue()
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        title = tk.Label(
            self.root,
            text="Realtime Telemetry",
            bg="#111111",
            fg="#f4f4f4",
            font=("TkDefaultFont", 13, "bold"),
        )
        title.pack(pady=(10, 8))

        grid = tk.Frame(self.root, bg="#111111")
        grid.pack(fill="both", expand=True, padx=12, pady=6)

        fields = [
            ("mode", "Mode"),
            ("yaw", "Yaw (deg)"),
            ("yaw_rate", "Yaw rate (deg/s)"),
            ("rpm_l", "RPM Left"),
            ("rpm_r", "RPM Right"),
            ("v_l", "V Left (cm/s)"),
            ("v_r", "V Right (cm/s)"),
            ("v", "V Robot (cm/s)"),
            ("enc_l", "Encoder Left"),
            ("enc_r", "Encoder Right"),
            ("pwm_l", "PWM Left"),
            ("pwm_r", "PWM Right"),
        ]
        for idx, (key, title_text) in enumerate(fields):
            k = tk.Label(grid, text=title_text, anchor="w", bg="#111111", fg="#8cc8ff")
            v = tk.Label(grid, text="--", anchor="w", bg="#111111", fg="#f7f7f7")
            k.grid(row=idx, column=0, sticky="w", padx=(0, 18), pady=2)
            v.grid(row=idx, column=1, sticky="w", pady=2)
            self.labels[key] = v

        self.root.after(80, self._drain_queue)

    def _on_close(self) -> None:
        self.closed = True
        self.root.destroy()

    def _drain_queue(self) -> None:
        if self.closed:
            return
        try:
            while True:
                payload = self.queue.get_nowait()
                if payload is None:
                    self.closed = True
                    self.root.destroy()
                    return
                for key, value in payload.items():
                    if key in self.labels:
                        self.labels[key].config(text=value)
        except queue.Empty:
            pass
        self.root.after(80, self._drain_queue)

    def run(self) -> None:
        self.root.mainloop()


class WebTelemetryServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._latest: Dict[str, str] = {}
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update(self, payload: Dict[str, str]) -> None:
        with self._lock:
            self._latest = dict(payload)

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, body: bytes, content_type: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/" or self.path == "/index.html":
                    self._send(_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if self.path == "/api/telemetry":
                    with parent._lock:
                        body = json.dumps(parent._latest).encode("utf-8")
                    self._send(body, "application/json; charset=utf-8")
                    return
                self.send_response(404)
                self.end_headers()

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


_DASHBOARD_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>STM32 Telemetry</title>
  <style>
    body { font-family: sans-serif; background:#111; color:#eee; margin:16px; }
    .grid { display:grid; grid-template-columns:repeat(4,minmax(150px,1fr)); gap:8px; margin-bottom:12px; }
    .card { background:#1c1c1c; border:1px solid #333; padding:8px; border-radius:8px; }
    .k { color:#9ad1ff; font-size:12px; }
    .v { font-size:18px; font-weight:700; }
    canvas { width:100%; max-width:1100px; height:360px; border:1px solid #333; background:#0d0d0d; }
  </style>
</head>
<body>
  <h2>STM32 Realtime Telemetry</h2>
  <div class="grid" id="cards"></div>
  <canvas id="plot" width="1100" height="360"></canvas>
<script>
const keys = ["mode","yaw","yaw_rate","rpm_l","rpm_r","v_l","v_r","v","enc_l","enc_r","pwm_l","pwm_r"];
const cards = document.getElementById("cards");
const vals = {};
keys.forEach(k => {
  const c = document.createElement("div");
  c.className = "card";
  c.innerHTML = `<div class="k">${k}</div><div class="v" id="v_${k}">--</div>`;
  cards.appendChild(c);
  vals[k] = document.getElementById(`v_${k}`);
});
const maxN = 300;
const series = { yaw_rate: [], v: [], rpm_l: [], rpm_r: [] };
const canvas = document.getElementById("plot");
const ctx = canvas.getContext("2d");

function pushSeries(name, value) {
  const arr = series[name];
  arr.push(value);
  if (arr.length > maxN) arr.shift();
}
function drawLine(arr, color, minY, maxY) {
  if (arr.length < 2) return;
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
  for (let i=0;i<arr.length;i++) {
    const x = (i/(maxN-1))*canvas.width;
    const y = canvas.height - ((arr[i]-minY)/(maxY-minY))*canvas.height;
    if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  ctx.stroke();
}
function draw() {
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.strokeStyle = "#333"; ctx.lineWidth=1;
  for (let i=1;i<6;i++) { const y=(i/6)*canvas.height; ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(canvas.width,y); ctx.stroke(); }
  const all = [...series.yaw_rate, ...series.v, ...series.rpm_l, ...series.rpm_r];
  let minY = -1, maxY = 1;
  if (all.length) { minY = Math.min(...all)-1; maxY = Math.max(...all)+1; if (maxY-minY < 5) { maxY=minY+5; } }
  drawLine(series.yaw_rate, "#ffb347", minY, maxY);
  drawLine(series.v, "#74ff74", minY, maxY);
  drawLine(series.rpm_l, "#6bc1ff", minY, maxY);
  drawLine(series.rpm_r, "#ff7ad9", minY, maxY);
}
async function tick() {
  try {
    const r = await fetch("/api/telemetry", {cache:"no-store"});
    const d = await r.json();
    keys.forEach(k => vals[k].textContent = d[k] ?? "--");
    const yawRate = parseFloat(d.yaw_rate ?? "nan");
    const v = parseFloat(d.v ?? "nan");
    const rpmL = parseFloat(d.rpm_l ?? "nan");
    const rpmR = parseFloat(d.rpm_r ?? "nan");
    if (!Number.isNaN(yawRate)) pushSeries("yaw_rate", yawRate);
    if (!Number.isNaN(v)) pushSeries("v", v);
    if (!Number.isNaN(rpmL)) pushSeries("rpm_l", rpmL);
    if (!Number.isNaN(rpmR)) pushSeries("rpm_r", rpmR);
    draw();
  } catch (_) {}
}
setInterval(tick, 100);
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Live keyboard control from Pi to STM32")
    parser.add_argument("--port", default=None, help="Serial port to STM32")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate")
    parser.add_argument("--no-gui", action="store_true", help="Disable telemetry GUI window")
    args = parser.parse_args()

    selected_port = args.port if args.port else pick_default_port()
    if not selected_port:
        print("[WARN] No serial ports found. Plug board and keep tool running.")
        selected_port = "/dev/ttyACM0"

    ser = open_serial(selected_port, args.baud)
    if ser is None:
        print("[INFO] Will keep retrying every 1s while running.")

    print("=== PI LIVE CONTROL ===")
    print("Arrow Up    -> hold: forward")
    print("Arrow Down  -> hold: backward")
    print("Arrow Left  -> hold: turn left continuous")
    print("Arrow Right -> hold: turn right continuous")
    print("x/space     -> stop immediately")
    print("t           -> motor test (1s)")
    print("q           -> quit tool")
    print()

    gui: Optional[TelemetryWindow] = None
    gui_thread: Optional[threading.Thread] = None
    web_dashboard: Optional[WebTelemetryServer] = None
    if not args.no_gui:
        can_open_tk = (tk is not None) and (bool(os.environ.get("DISPLAY")) or os.name == "nt")
        if not can_open_tk:
            web_dashboard = WebTelemetryServer()
            web_dashboard.start()
            print("[INFO] No DISPLAY. Web telemetry dashboard: http://127.0.0.1:8765")
        else:
            try:
                gui = TelemetryWindow()
                gui_thread = threading.Thread(target=gui.run, daemon=True)
                gui_thread.start()
                print("[INFO] Telemetry GUI started.")
            except Exception as e:
                gui = None
                web_dashboard = WebTelemetryServer()
                web_dashboard.start()
                print(f"[WARN] Cannot start telemetry GUI: {e}")
                print("[INFO] Fallback web dashboard: http://127.0.0.1:8765")

    old_settings = termios.tcgetattr(sys.stdin.fileno())
    tty.setraw(sys.stdin.fileno())
    last_sent = 0.0
    send_interval = 0.06
    hold_timeout = 0.18
    # Bridge the terminal's initial key-repeat delay (usually ~300-500ms)
    # so holding a key does not create a "1 pulse -> pause -> continuous" gap.
    repeat_grace_s = 0.40
    current_cmd = b"q"  # q = stop in firmware
    last_motion_key_ts = 0.0
    motion_grace_until = 0.0
    serial_text_buffer = ""

    try:
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.01)
            if ready:
                key = read_key_blocking()
                if key == "q":
                    print("\nExit.")
                    break

                if key in ("\x1b[A", "w", "W"):
                    current_cmd = b"f"
                    now_key = time.time()
                    last_motion_key_ts = now_key
                    motion_grace_until = now_key + repeat_grace_s
                    print("\rMODE: FORWARD ", end="", flush=True)
                elif key in ("\x1b[B", "s", "S"):
                    current_cmd = b"b"
                    now_key = time.time()
                    last_motion_key_ts = now_key
                    motion_grace_until = now_key + repeat_grace_s
                    print("\rMODE: BACKWARD", end="", flush=True)
                elif key in ("\x1b[D", "a", "A"):
                    current_cmd = b"l"
                    now_key = time.time()
                    last_motion_key_ts = now_key
                    motion_grace_until = now_key + repeat_grace_s
                    print("\rMODE: LEFT    ", end="", flush=True)
                elif key in ("\x1b[C", "d", "D"):
                    current_cmd = b"r"
                    now_key = time.time()
                    last_motion_key_ts = now_key
                    motion_grace_until = now_key + repeat_grace_s
                    print("\rMODE: RIGHT   ", end="", flush=True)
                elif key in ("x", "X", " "):
                    if ser is not None:
                        ser.write(b"q")
                    current_cmd = b"q"
                    last_sent = 0.0
                    print("\rMODE: STOP    ", end="", flush=True)
                elif key in ("t", "T"):
                    if ser is not None:
                        ser.write(b"t")
                    current_cmd = b"q"
                    last_sent = 0.0
                    print("\rMODE: TEST1S  ", end="", flush=True)

            now = time.time()
            if ser is None:
                if now - last_sent >= 1.0:
                    selected_port = args.port if args.port else (pick_default_port() or selected_port)
                    ser = open_serial(selected_port, args.baud)
                    last_sent = now
                time.sleep(0.02)
                continue

            # Keyboard auto-repeat only appears while key is held.
            # If no fresh directional key for a short window, treat as key release -> STOP.
            if current_cmd in (b"f", b"b", b"l", b"r") and (now > motion_grace_until) and ((now - last_motion_key_ts) > hold_timeout):
                current_cmd = b"q"
                try:
                    ser.write(b"q")
                except Exception:
                    pass
                print("\rMODE: STOP    ", end="", flush=True)

            # Keepalive while motion command is active.
            try:
                if current_cmd in (b"f", b"b", b"l", b"r") and now - last_sent >= send_interval:
                    ser.write(current_cmd)
                    last_sent = now

                # Parse MCU logs and telemetry lines.
                data = ser.read(256)
                if data:
                    try:
                        serial_text_buffer += data.decode("utf-8", errors="ignore")
                        while "\n" in serial_text_buffer:
                            line, serial_text_buffer = serial_text_buffer.split("\n", 1)
                            line = line.strip()
                            if not line:
                                continue
                            tel = parse_tel_line(line)
                            if tel is not None:
                                if gui is not None and not gui.closed:
                                    gui.queue.put(tel)
                                if web_dashboard is not None:
                                    web_dashboard.update(tel)
                            else:
                                print(f"\n[STM32] {line}")
                    except Exception:
                        pass
            except serial.SerialException as e:
                print(f"\n[WARN] Serial lost: {e}")
                try:
                    ser.close()
                except Exception:
                    pass
                ser = None
                current_cmd = b"q"
                last_sent = 0.0

            time.sleep(0.005)
    finally:
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_settings)
        if gui is not None and not gui.closed:
            try:
                gui.queue.put(None)
            except Exception:
                pass
        if web_dashboard is not None:
            web_dashboard.stop()
        if ser is not None:
            ser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
