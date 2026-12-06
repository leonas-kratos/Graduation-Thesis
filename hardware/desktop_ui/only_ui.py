#!/usr/bin/env python3
"""
UWB Only UI + Interactive Raspberry Pi Terminal
===============================================
Chế độ ONLY UI kết hợp TERMINAL NHÚNG SSH TRỰC TIẾP VÀO PI:
- Bên trái: Đồ thị 2D Realtime theo dõi vị trí (CNN-EKF, LSE), vẽ vết xe chạy, góc Yaw, vận tốc V.
- Bên phải:
    1. Trình Terminal nhúng SSH tương tác 2 chiều:
       Tự động SSH vào gialong-pi@100.76.225.127 và chuyển ngay vào thư mục:
       /home/gialong-pi/uwb/uwb_robot_localization/leonas/CAR/bing/forPi
       Hỗ trợ gửi phím điều khiển bàn phím (W, A, S, D, Arrow keys, Ctrl+C...) để lái xe trực tiếp!
    2. Các nút tắt (Quick Actions):
       - Chạy realtime_cnnekf.py
       - Chạy autopilot_cnnekf.py --traj realtime
       - Dừng khẩn cấp (Ctrl+C / Stop)
    3. Bộ chọn quỹ đạo mẫu tham chiếu (setup.txt) & Xóa vết xe chạy.
"""

import sys
import os
import re
import json
import socket
import threading
import time
import pty
import select
from typing import List, Tuple

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QTextEdit, QGroupBox, QSpinBox,
    QSplitter, QMessageBox, QComboBox, QPlainTextEdit
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QColor, QTextCursor, QKeyEvent

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.image as mpimg

BG_EXTENT_MM = [-1250.0, 11626.4, -1050.0, 6900.8]
BG_IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bg_315G2.png")
if not os.path.exists(BG_IMAGE_PATH):
    BG_IMAGE_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "raw", "Moving", "realtime", "315G2.drawio.png",
    )


DEFAULT_PI_USER = "gialong-pi"
DEFAULT_PI_IP = "100.76.225.127"
DEFAULT_PI_DIR = "/home/gialong-pi/uwb/uwb_robot_localization/leonas/CAR/bing/forPi"
DEFAULT_TELEMETRY_PORT = 9876

# Tọa độ 4 Anchors cố định trong sân thử nghiệm (mm)
DEFAULT_ANCHORS = {
    "0x1001": (0.0, 0.0),
    "0x1002": (0.0, 5909.0),
    "0x1003": (10236.0, 5909.0),
    "0x1004": (10236.0, 0.0),
}


class TelemetryReceiver(QObject):
    data_received = pyqtSignal(dict)

    def __init__(self, port=DEFAULT_TELEMETRY_PORT):
        super().__init__()
        self.port = port
        self.running = False
        self.sock = None
        self.thread = None

    def start(self, port=None):
        if port is not None:
            self.port = port
        self.stop()
        self.running = True
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("0.0.0.0", self.port))
            self.sock.settimeout(0.5)
        except Exception as e:
            print(f"Lỗi mở UDP port {self.port}: {e}")
            return

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(4096)
                if data:
                    pkt = json.loads(data.decode("utf-8"))
                    self.data_received.emit(pkt)
            except socket.timeout:
                continue
            except Exception:
                continue

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None


class SSHPtyTerminal(QPlainTextEdit):
    """Terminal nhúng tương tác trực tiếp qua SSH PTY, hỗ trợ gõ phím điều khiển xe."""
    append_text_sig = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.master_fd = None
        self.proc = None
        self.running = False
        self.reader_thread = None

        # Giao diện kiểu Terminal console chuẩn
        self.setStyleSheet(
            "background-color: #0c1017; color: #39ff14; font-family: monospace; font-size: 12px; border-radius: 4px;"
        )
        self.setMaximumBlockCount(2500)
        self.append_text_sig.connect(self._handle_append_text)

    def start_ssh(self, user=DEFAULT_PI_USER, host=DEFAULT_PI_IP, workdir=DEFAULT_PI_DIR):
        self.stop_ssh()
        try:
            self.master_fd, slave_fd = pty.openpty()
            # Khởi động SSH interactive với bash login vào thẳng workdir
            cmd = [
                "ssh", "-tt",
                "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=15",
                f"{user}@{host}",
                f"cd {workdir} && exec bash --login"
            ]
            import subprocess
            self.proc = subprocess.Popen(
                cmd,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                close_fds=True
            )
            os.close(slave_fd)
            self.running = True

            self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self.reader_thread.start()
            self.append_text_sig.emit(f"🔌 Đang kết nối SSH tới {user}@{host}:{workdir}...\n")
        except Exception as e:
            self.append_text_sig.emit(f"❌ Không thể mở SSH PTY Terminal: {e}\n")

    def _read_loop(self):
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        while self.running and self.master_fd is not None:
            try:
                r, _, _ = select.select([self.master_fd], [], [], 0.1)
                if r:
                    data = os.read(self.master_fd, 2048)
                    if not data:
                        break
                    text = data.decode("utf-8", errors="ignore")
                    # Xử lý carriage return và mã màu ANSI đơn giản
                    clean_text = ansi_escape.sub('', text).replace("\r\n", "\n").replace("\r", "\n")
                    self.append_text_sig.emit(clean_text)
            except Exception:
                break
        self.append_text_sig.emit("\n[!] Phiên SSH đã kết thúc.\n")

    def _handle_append_text(self, text: str):
        self.moveCursor(QTextCursor.End)
        self.insertPlainText(text)
        self.moveCursor(QTextCursor.End)

    def write_to_pty(self, data: bytes):
        if self.master_fd is not None and self.running:
            try:
                os.write(self.master_fd, data)
            except Exception:
                pass

    def send_cmd(self, cmd_str: str):
        """Gửi 1 chuỗi lệnh có xuống dòng."""
        if not cmd_str.endswith("\n"):
            cmd_str += "\n"
        self.write_to_pty(cmd_str.encode("utf-8"))

    def send_ctrl_c(self):
        """Gửi ngắt Ctrl+C dừng chương trình."""
        self.write_to_pty(b"\x03")

    def keyPressEvent(self, event: QKeyEvent):
        """Bắt trực tiếp phím gõ từ người dùng và đẩy ngay vào PTY (hỗ trợ lái xe bằng W,A,S,D, Mũi tên)."""
        if not self.running or self.master_fd is None:
            super().keyPressEvent(event)
            return

        key = event.key()
        text = event.text()

        # Xử lý các tổ hợp phím đặc biệt
        if event.modifiers() == Qt.ControlModifier:
            if key == Qt.Key_C:
                self.write_to_pty(b"\x03")
                return
            elif key == Qt.Key_D:
                self.write_to_pty(b"\x04")
                return
            elif key == Qt.Key_Z:
                self.write_to_pty(b"\x1a")
                return

        # Phím mũi tên (Arrow keys cho Teleop lái xe)
        if key == Qt.Key_Up:
            self.write_to_pty(b"\x1b[A")
        elif key == Qt.Key_Down:
            self.write_to_pty(b"\x1b[B")
        elif key == Qt.Key_Right:
            self.write_to_pty(b"\x1b[C")
        elif key == Qt.Key_Left:
            self.write_to_pty(b"\x1b[D")
        elif key == Qt.Key_Return or key == Qt.Key_Enter:
            self.write_to_pty(b"\r")
        elif key == Qt.Key_Backspace:
            self.write_to_pty(b"\x7f")
        elif key == Qt.Key_Tab:
            self.write_to_pty(b"\t")
        elif key == Qt.Key_Space:
            self.write_to_pty(b" ")
        elif text:
            self.write_to_pty(text.encode("utf-8"))
        else:
            super().keyPressEvent(event)

    def stop_ssh(self):
        self.running = False
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except Exception:
                pass
            self.master_fd = None


class OnlyUIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🚗 UWB Only UI + Interactive Raspberry Pi Terminal")
        self.resize(1450, 920)

        # Dữ liệu vị trí & quỹ đạo
        self.waypoints: List[Tuple[float, float]] = []
        self.car_pos: Tuple[float, float] = (None, None)
        self.lse_pos: Tuple[float, float] = (None, None)
        self.car_yaw: float = None  # Mới mở ra đứng yên: KHÔNG CÓ GÓC YAW
        self.car_v: float = 0.0
        self.car_traj_history: List[Tuple[float, float]] = []
        self.anchors = dict(DEFAULT_ANCHORS)
        self._prev_pos_for_yaw = None

        # Nạp background 315G2
        self.bg_img = None
        if os.path.exists(BG_IMAGE_PATH):
            try:
                self.bg_img = mpimg.imread(BG_IMAGE_PATH)
            except Exception as e:
                print(f"Lỗi load bg: {e}")

        self.packet_count = 0
        self.last_packet_time = 0.0
        self._need_redraw = False

        self.init_ui()

        # Telemetry receiver
        self.telem = TelemetryReceiver(DEFAULT_TELEMETRY_PORT)
        self.telem.data_received.connect(self.on_telemetry_received)
        self.telem.start()

        # Render timer (10 FPS = 100ms)
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(100)
        self.render_timer.timeout.connect(self.check_redraw)
        self.render_timer.start()

        # Watchdog kiểm tra tín hiệu từ Pi
        self.watchdog_timer = QTimer(self)
        self.watchdog_timer.setInterval(1000)
        self.watchdog_timer.timeout.connect(self.check_pi_connection)
        self.watchdog_timer.start()

        # Tự động SSH vào Pi sau 400ms
        QTimer.singleShot(400, self.terminal.start_ssh)

    def get_local_ip(self) -> str:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("100.76.225.127", 22))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "100.68.95.86"

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # ── CỘT TRÁI: ĐỒ THỊ 2D MATPLOTLIB ──────────────────────────────────
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.fig = Figure(figsize=(7.5, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.ax = self.fig.add_subplot(111)

        left_layout.addWidget(self.toolbar)
        left_layout.addWidget(self.canvas)

        hint_label = QLabel(
            "💡 Click <b>Chuột Trái</b> lên bản đồ để thêm Waypoint | Click <b>Chuột Phải</b> để xóa điểm cuối"
        )
        hint_label.setStyleSheet("color: #1a5276; padding: 6px; background: #eaf2f8; border-radius: 4px; font-size: 12px;")
        left_layout.addWidget(hint_label)

        # Hộp thông số xe Realtime
        status_box = QGroupBox("📍 Vị trí xe & Thuật toán chính (Realtime Localization)")
        status_box.setStyleSheet(
            "QGroupBox { font-weight: bold; color: #154360; border: 2px solid #5dade2; border-radius: 6px; margin-top: 6px; padding: 8px;} "
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        status_grid = QGridLayout(status_box)

        self.lbl_telem_pos = QLabel("CNN-EKF (Chính): X = ---- mm  |  Y = ---- mm")
        self.lbl_telem_lse = QLabel("LSE Raw (Phụ):   X = ---- mm  |  Y = ---- mm")
        self.lbl_telem_motion = QLabel("Vận tốc V: 0.00 m/s  |  Góc Yaw: ----° (Chờ di chuyển)")
        self.lbl_telem_status = QLabel("Trạng thái: ⏳ CHỜ TÍN HIỆU TỪ RASPBERRY PI...")

        self.lbl_telem_pos.setFont(QFont("Monospace", 12, QFont.Bold))
        self.lbl_telem_pos.setStyleSheet("color: #b03a2e;")
        self.lbl_telem_lse.setFont(QFont("Monospace", 10))
        self.lbl_telem_lse.setStyleSheet("color: #7d3c98;")
        self.lbl_telem_motion.setFont(QFont("Monospace", 11, QFont.Bold))
        self.lbl_telem_motion.setStyleSheet("color: #117864;")
        self.lbl_telem_status.setFont(QFont("Monospace", 11, QFont.Bold))
        self.lbl_telem_status.setStyleSheet("color: #d35400;")

        status_grid.addWidget(self.lbl_telem_pos, 0, 0)
        status_grid.addWidget(self.lbl_telem_lse, 0, 1)
        status_grid.addWidget(self.lbl_telem_motion, 1, 0)
        status_grid.addWidget(self.lbl_telem_status, 1, 1)
        left_layout.addWidget(status_box)

        splitter.addWidget(left_widget)

        # ── CỘT PHẢI: SSH TERMINAL & ĐIỀU KHIỂN PI ─────────────────────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 1. Trình Terminal nhúng vào thẳng folder forPi
        term_box = QGroupBox("💻 Raspberry Pi Interactive Terminal (gialong-pi@100.76.225.127:forPi)")
        term_box.setStyleSheet(
            "QGroupBox { font-weight: bold; color: #1e8449; border: 2px solid #2ecc71; border-radius: 6px; margin-top: 6px; padding: 6px;} "
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        )
        term_layout = QVBoxLayout(term_box)

        self.terminal = SSHPtyTerminal()
        term_layout.addWidget(self.terminal)

        # Hàng nút tắt nhanh gửi lệnh vào terminal
        btn_quick_row = QHBoxLayout()

        self.btn_run_tracking = QPushButton("▶️ Chạy Định Vị (realtime_cnnekf)")
        self.btn_run_tracking.setStyleSheet("background-color: #17a2b8; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
        self.btn_run_tracking.clicked.connect(self.quick_run_tracking)
        btn_quick_row.addWidget(self.btn_run_tracking)

        self.btn_run_auto = QPushButton("🚀 Chạy Autopilot (realtime)")
        self.btn_run_auto.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
        self.btn_run_auto.clicked.connect(self.quick_run_autopilot)
        btn_quick_row.addWidget(self.btn_run_auto)

        self.btn_send_ctrl_c = QPushButton("🛑 Dừng Xe / Hủy (Ctrl + C)")
        self.btn_send_ctrl_c.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
        self.btn_send_ctrl_c.clicked.connect(self.terminal.send_ctrl_c)
        btn_quick_row.addWidget(self.btn_send_ctrl_c)

        self.btn_reconnect_ssh = QPushButton("🔄 Kết nối lại SSH")
        self.btn_reconnect_ssh.setStyleSheet("background-color: #6c757d; color: white; padding: 6px; border-radius: 4px;")
        self.btn_reconnect_ssh.clicked.connect(self.terminal.start_ssh)
        btn_quick_row.addWidget(self.btn_reconnect_ssh)

        term_layout.addLayout(btn_quick_row)
        right_layout.addWidget(term_box)

        # 2. Hộp công cụ Quỹ đạo & Xóa vết
        tools_box = QGroupBox("⚙️ Lộ trình tham chiếu & Bản đồ")
        tools_layout = QGridLayout(tools_box)

        tools_layout.addWidget(QLabel("Mẫu tham chiếu:"), 0, 0)
        self.cb_trajs = QComboBox()
        self.cb_trajs.addItem("Trống (Chỉ theo dõi xe)", [])
        self.cb_trajs.addItem("Realtime (8610 x 3180 mm)", [
            (301.0, 789.0), (301.0 + 8610.0, 789.0),
            (301.0 + 8610.0, 789.0 + 3180.0), (301.0, 789.0 + 3180.0),
            (301.0, 789.0)
        ])
        self.cb_trajs.addItem("Rectangle (8294 x 3609 mm)", [
            (301.0, 789.0), (301.0 + 8294.0, 789.0),
            (301.0 + 8294.0, 789.0 + 3609.0), (301.0, 789.0 + 3609.0),
            (301.0, 789.0)
        ])
        self.cb_trajs.addItem("Square (2400 x 3618 mm)", [
            (6163.0, 789.0), (6163.0 + 2400.0, 789.0),
            (6163.0 + 2400.0, 789.0 + 3618.0), (6163.0, 789.0 + 3618.0),
            (6163.0, 789.0)
        ])
        self.cb_trajs.addItem("Straight line (301, 789 -> 6163, 789 mm)", [
            (301.0, 789.0), (6163.0, 789.0)
        ])
        self.cb_trajs.currentIndexChanged.connect(self.on_traj_preset_changed)
        tools_layout.addWidget(self.cb_trajs, 0, 1)

        btn_clear_traj = QPushButton("Xóa lộ trình")
        btn_clear_traj.clicked.connect(self.clear_waypoints)
        tools_layout.addWidget(btn_clear_traj, 0, 2)

        self.btn_clear_trail = QPushButton("🧹 Xóa vết xe chạy")
        self.btn_clear_trail.setStyleSheet("background-color: #f39c12; color: white; font-weight: bold; border-radius: 4px;")
        self.btn_clear_trail.clicked.connect(self.clear_trajectory_trail)
        tools_layout.addWidget(self.btn_clear_trail, 0, 3)

        right_layout.addWidget(tools_box)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        # Matplotlib click
        self.canvas.mpl_connect("button_press_event", self.on_map_click)
        self.plot_map()

    def quick_run_tracking(self):
        """Chạy realtime_cnnekf ngay trong terminal."""
        self.terminal.send_cmd("python3 realtime_cnnekf.py")
        self.terminal.setFocus()

    def quick_run_autopilot(self):
        """Chạy autopilot_cnnekf với lộ trình hiện tại hoặc mặc định."""
        if len(self.waypoints) >= 2:
            wp_str = ";".join([f"{p[0]:.1f},{p[1]:.1f}" for p in self.waypoints])
            cmd = f"python3 autopilot_cnnekf.py --waypoints '{wp_str}'"
        else:
            cmd = "python3 autopilot_cnnekf.py --traj realtime"
        self.terminal.send_cmd(cmd)
        self.terminal.setFocus()

    def on_traj_preset_changed(self, idx):
        pts = self.cb_trajs.itemData(idx)
        if pts:
            self.waypoints = list(pts)
        else:
            self.waypoints = []
        self.plot_map()

    def clear_waypoints(self):
        self.waypoints.clear()
        self.cb_trajs.setCurrentIndex(0)
        self.plot_map()

    def clear_trajectory_trail(self):
        self.car_traj_history.clear()
        self.plot_map()

    def on_map_click(self, event):
        if event.inaxes != self.ax:
            return
        if self.toolbar.mode != "":
            return

        x = round(float(event.xdata), 1)
        y = round(float(event.ydata), 1)

        if event.button == 1:
            self.waypoints.append((x, y))
            self.plot_map()
        elif event.button == 3:
            if self.waypoints:
                self.waypoints.pop()
                self.plot_map()

    def on_telemetry_received(self, data: dict):
        x = data.get("x")
        y = data.get("y")
        yaw = data.get("yaw", 0.0)
        v = data.get("v", 0.0)
        status = data.get("nav_status", "")
        wp_idx = data.get("wp_idx", 0)
        dist = data.get("dist_to_wp", 0.0)
        lse_x = data.get("lse_x")
        lse_y = data.get("lse_y")

        now = time.time()
        self.last_packet_time = now
        self.packet_count += 1

        if lse_x is not None and lse_y is not None:
            self.lse_pos = (lse_x, lse_y)
            self.lbl_telem_lse.setText(f"LSE Raw (Phụ):   X = {lse_x:6.1f} mm  |  Y = {lse_y:6.1f} mm")

        if x is not None and y is not None:
            # ── CẬP NHẬT GÓC HƯỚNG TỪ VECTOR DI CHUYỂN UWB ──
            if yaw is not None:
                self.car_yaw = float(yaw)
            else:
                if self._prev_pos_for_yaw is None:
                    self._prev_pos_for_yaw = (x, y)
                else:
                    dx = x - self._prev_pos_for_yaw[0]
                    dy = y - self._prev_pos_for_yaw[1]
                    dist_moved = (dx**2 + dy**2)**0.5
                    if dist_moved >= 40.0:  # Đã đi được >= 4cm
                        import math
                        self.car_yaw = math.degrees(math.atan2(dy, dx))
                        self._prev_pos_for_yaw = (x, y)

            self.car_pos = (x, y)
            self.car_v = v
            self.car_traj_history.append((x, y))
            if len(self.car_traj_history) > 5000:
                self.car_traj_history.pop(0)

            self.lbl_telem_pos.setText(f"CNN-EKF (Chính): X = {x:6.1f} mm  |  Y = {y:6.1f} mm")
            if self.car_yaw is not None:
                self.lbl_telem_motion.setText(f"Vận tốc V: {v:4.2f} m/s  |  Góc Yaw: {self.car_yaw:+5.1f}°")
            else:
                self.lbl_telem_motion.setText(f"Vận tốc V: {v:4.2f} m/s  |  Góc Yaw: ----° (Chờ di chuyển)")

            status_text = f"🟢 ĐANG NHẬN DỮ LIỆU (#{self.packet_count})"
            if status:
                status_text += f" | {status}"
            if dist > 0:
                status_text += f" (WP{wp_idx}, d={dist/10:.0f}cm)"

            self.lbl_telem_status.setText(status_text)
            self.lbl_telem_status.setStyleSheet("color: #27ae60;")

            self._need_redraw = True

    def check_pi_connection(self):
        if self.last_packet_time > 0 and (time.time() - self.last_packet_time > 2.5):
            self.lbl_telem_status.setText("⚠️ MẤT TÍN HIỆU TỪ PI (CHỜ GÓI MỚI...)")
            self.lbl_telem_status.setStyleSheet("color: #e67e22;")

    def check_redraw(self):
        if self._need_redraw:
            self._need_redraw = False
            self.plot_map()

    def plot_map(self):
        self.ax.clear()
        self.ax.set_title("🗺️ UWB 2D Realtime Algorithm Trajectory Monitor (Room 315G2)", fontsize=12, fontweight="bold")
        self.ax.set_xlabel("X (mm)", fontsize=10)
        self.ax.set_ylabel("Y (mm)", fontsize=10)
        self.ax.grid(True, linestyle="--", alpha=0.4)

        # 0. Background 315G2
        if hasattr(self, "bg_img") and self.bg_img is not None:
            self.ax.imshow(self.bg_img, extent=BG_EXTENT_MM, origin="upper", alpha=0.9, zorder=1)

        # 1. 4 Anchors UWB
        for aid, (ax, ay) in self.anchors.items():
            self.ax.scatter(ax, ay, c="red", marker="^", s=130, zorder=5)
            self.ax.text(ax + 80, ay + 80, f"{aid}\n({ax:.0f}, {ay:.0f})",
                         fontsize=8, fontweight="bold", color="darkred")

        # 2. Lộ trình tham chiếu
        if len(self.waypoints) > 0:
            wx = [p[0] for p in self.waypoints]
            wy = [p[1] for p in self.waypoints]
            self.ax.plot(wx, wy, "o--", color="#0055ff", linewidth=2, markersize=6, label="Reference Path", zorder=4)
            for i, (px, py) in enumerate(self.waypoints):
                lbl = f"WP0 (Start)" if i == 0 else (f"End" if i == len(self.waypoints) - 1 else f"WP{i}")
                self.ax.text(px + 60, py - 100, lbl, fontsize=8, fontweight="bold", color="#0033aa")

        # 3. Vết di chuyển thực tế (CNN-EKF Track)
        if len(self.car_traj_history) > 1:
            hx = [p[0] for p in self.car_traj_history]
            hy = [p[1] for p in self.car_traj_history]
            self.ax.plot(hx, hy, "-", color="#28a745", linewidth=2.2, alpha=0.85, label="Main Algorithm Track (X,Y)", zorder=3)

        # 4. Vị trí phụ LSE
        if self.lse_pos[0] is not None:
            lx, ly = self.lse_pos
            self.ax.scatter(lx, ly, c="#ba68c8", marker="x", s=80, label="Raw LSE", zorder=5)

        # 5. Vị trí xe & Mũi tên Yaw
        if self.car_pos[0] is not None:
            cx, cy = self.car_pos
            self.ax.scatter(cx, cy, c="#e67e22", marker="o", s=250, edgecolors="black", linewidths=2.0, label="Robot Pos", zorder=7)

            if self.car_yaw is not None:
                arrow_len = 500.0  # mm
                import math
                rad = math.radians(self.car_yaw)
                dx = arrow_len * math.cos(rad)
                dy = arrow_len * math.sin(rad)
                self.ax.arrow(cx, cy, dx, dy, head_width=140, head_length=160, fc="#d35400", ec="black", linewidth=1.5, zorder=8)
                self.ax.text(cx + 80, cy + 80, f"Xe: ({cx:.0f}, {cy:.0f})\nYaw: {self.car_yaw:.1f}°",
                             fontsize=9, fontweight="bold", color="#a04000", zorder=9)
            else:
                self.ax.text(cx + 80, cy + 80, f"Xe: ({cx:.0f}, {cy:.0f})\n(Chờ di chuyển)",
                             fontsize=9, fontweight="bold", color="#a04000", zorder=9)

        self.ax.set_xlim(-1250, 11626)
        self.ax.set_ylim(-1050, 6900)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.legend(loc="upper right", fontsize=8)
        self.canvas.draw()

    def closeEvent(self, event):
        self.telem.stop()
        self.terminal.stop_ssh()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = OnlyUIWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
