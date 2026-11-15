#!/usr/bin/env python3
"""
UWB Autopilot PC Control Panel
==============================
Giao diện điều khiển xe tự hành & Giám sát vị trí thời gian thực qua UWB CNN-EKF:
- Hiển thị vị trí thực tế của xe liên tục (Realtime CNN-EKF Localization & LSE)
- Đồ thị 2D trực quan (4 UWB Anchors, Vết đường xe đi CNN-EKF, Lộ trình Waypoint)
- 2 cách chọn lộ trình cho xe:
    1. Nhập tay tọa độ X, Y (mm)
    2. Click chuột lên đồ thị 2D (Chuột trái: thêm điểm, Chuột phải: xóa điểm)
- Hai chế độ linh hoạt:
    • 📡 Bật/Tắt định vị xe Realtime (Giám sát vị trí khi xe đứng yên hoặc lái bằng tay)
    • ▶️ START Autopilot: Xe tự động chạy bám theo các điểm đã chọn bằng Pure Pursuit
- Nút Dừng khẩn cấp (Emergency Stop)
"""

import sys
import os
import re
import json
import socket
import subprocess
import threading
import time
from typing import List, Tuple

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QTextEdit, QGroupBox, QDoubleSpinBox,
    QCheckBox, QSplitter, QMessageBox, QFrame, QRadioButton, QButtonGroup
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QColor

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure


DEFAULT_PI_USER = "gialong-pi"
DEFAULT_PI_IP = "100.76.225.127"
DEFAULT_PI_DIR = "/home/gialong-pi/uwb/uwb_robot_localization/leonas/CAR/bing/forPi"
LOCAL_TELEMETRY_PORT = 9876


class TelemetryReceiver(QObject):
    data_received = pyqtSignal(dict)

    def __init__(self, port=LOCAL_TELEMETRY_PORT):
        super().__init__()
        self.port = port
        self.running = False
        self.sock = None
        self.thread = None

    def start(self):
        self.running = True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("0.0.0.0", self.port))
            self.sock.settimeout(0.5)
        except Exception as e:
            print(f"Lỗi bind socket UDP port {self.port}: {e}")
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


class AutopilotUI(QMainWindow):
    append_log_sig = pyqtSignal(str)
    process_finished_sig = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🚗 UWB Autonomous Car Control Center (CNN-EKF Realtime Tracking)")
        self.resize(1350, 900)

        # Trạng thái dữ liệu
        self.waypoints: List[Tuple[float, float]] = []  # Đơn vị mm
        self.car_pos: Tuple[float, float] = (None, None)
        self.lse_pos: Tuple[float, float] = (None, None)
        self.car_yaw: float = 0.0
        self.car_v: float = 0.0
        self.car_traj_history: List[Tuple[float, float]] = []
        self._prev_motion_pos = None  # Điểm mốc để tính góc hướng khi xe di chuyển
        self._motion_yaw = None
        self.anchors = {
            "0x1001": (0.0, 0.0),
            "0x1002": (0.0, 5909.0),
            "0x1003": (10236.0, 5909.0),
            "0x1004": (10236.0, 0.0),
        }

        self.pi_process = None
        self.ssh_thread = None
        self.current_running_mode = None  # 'TRACKING_ONLY' hoặc 'AUTOPILOT'

        self.init_ui()

        # Telemetry receiver
        self.telem = TelemetryReceiver(LOCAL_TELEMETRY_PORT)
        self.telem.data_received.connect(self.on_telemetry)
        self.telem.start()

        # Timer vẽ lại đồ thị mượt mà (10 FPS = 100ms) để không bị đơ giật UI
        self._need_redraw = False
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(100)
        self.render_timer.timeout.connect(self.check_redraw)
        self.render_timer.start()

        self.append_log_sig.connect(self.log_text.append)
        self.process_finished_sig.connect(self.on_process_finished)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # ── KHỐI BÊN TRÁI: ĐỒ THỊ 2D ─────────────────────────────────────────
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        # Canvas Matplotlib
        self.fig = Figure(figsize=(7.5, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.ax = self.fig.add_subplot(111)

        left_layout.addWidget(self.toolbar)
        left_layout.addWidget(self.canvas)

        hint_label = QLabel("💡 <b>Thao tác:</b> Click <b>Chuột Trái</b> lên bản đồ để thêm Waypoint | Click <b>Chuột Phải</b> để xóa điểm cuối")
        hint_label.setStyleSheet("color: #1a5276; padding: 5px; background: #eaf2f8; border-radius: 4px; font-size: 12px;")
        left_layout.addWidget(hint_label)

        # Dashboard thông số xe thời gian thực (CNN-EKF)
        status_box = QGroupBox("📍 Vị trí xe thời gian thực (CNN-EKF Localization)")
        status_box.setStyleSheet("QGroupBox { font-weight: bold; color: #154360; border: 2px solid #5dade2; border-radius: 6px; margin-top: 6px; padding: 8px;} QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }")
        status_grid = QGridLayout(status_box)

        self.lbl_telem_pos = QLabel("CNN-EKF: X = ---- mm  |  Y = ---- mm")
        self.lbl_telem_lse = QLabel("LSE Raw: X = ---- mm  |  Y = ---- mm")
        self.lbl_telem_motion = QLabel("Vận tốc V: 0.00 m/s  |  Góc Yaw: 0.0°")
        self.lbl_telem_status = QLabel("Trạng thái: CHƯA KẾT NỐI XE")

        self.lbl_telem_pos.setFont(QFont("Monospace", 12, QFont.Bold))
        self.lbl_telem_pos.setStyleSheet("color: #b03a2e;")  # Đỏ cam nổi bật
        self.lbl_telem_lse.setFont(QFont("Monospace", 10))
        self.lbl_telem_lse.setStyleSheet("color: #7d3c98;")
        self.lbl_telem_motion.setFont(QFont("Monospace", 11, QFont.Bold))
        self.lbl_telem_motion.setStyleSheet("color: #117864;")
        self.lbl_telem_status.setFont(QFont("Monospace", 11, QFont.Bold))
        self.lbl_telem_status.setStyleSheet("color: #2874a6;")

        status_grid.addWidget(self.lbl_telem_pos, 0, 0)
        status_grid.addWidget(self.lbl_telem_lse, 0, 1)
        status_grid.addWidget(self.lbl_telem_motion, 1, 0)
        status_grid.addWidget(self.lbl_telem_status, 1, 1)
        left_layout.addWidget(status_box)

        splitter.addWidget(left_widget)

        # ── KHỐI BÊN PHẢI: BẢNG ĐIỂM, THAM SỐ, ĐIỀU KHIỂN ───────────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 1. Nhập tay tọa độ Waypoint
        input_box = QGroupBox("➕ 1. Thêm Waypoint (Nhập tay tọa độ)")
        input_layout = QGridLayout(input_box)
        input_layout.addWidget(QLabel("X (mm):"), 0, 0)
        self.txt_input_x = QLineEdit()
        self.txt_input_x.setPlaceholderText("VD: 2500")
        input_layout.addWidget(self.txt_input_x, 0, 1)

        input_layout.addWidget(QLabel("Y (mm):"), 0, 2)
        self.txt_input_y = QLineEdit()
        self.txt_input_y.setPlaceholderText("VD: 1500")
        input_layout.addWidget(self.txt_input_y, 0, 3)

        btn_add_pt = QPushButton("Thêm điểm")
        btn_add_pt.clicked.connect(self.add_manual_point)
        input_layout.addWidget(btn_add_pt, 0, 4)

        btn_add_curr_pos = QPushButton("📍 Lấy vị trí xe hiện tại làm điểm bắt đầu")
        btn_add_curr_pos.clicked.connect(self.add_current_car_pos)
        input_layout.addWidget(btn_add_curr_pos, 1, 0, 1, 5)

        right_layout.addWidget(input_box)

        # 2. Bảng Waypoints
        table_box = QGroupBox("📍 2. Danh sách Waypoints lộ trình")
        table_layout = QVBoxLayout(table_box)
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Điểm", "X (mm)", "Y (mm)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table_layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_del_sel = QPushButton("Xóa điểm chọn")
        btn_del_sel.clicked.connect(self.remove_selected_point)
        btn_clear = QPushButton("Xóa toàn bộ")
        btn_clear.clicked.connect(self.clear_all_waypoints)
        btn_row.addWidget(btn_del_sel)
        btn_row.addWidget(btn_clear)
        table_layout.addLayout(btn_row)
        right_layout.addWidget(table_box)

        # 3. Tham số Pure Pursuit
        config_box = QGroupBox("⚙️ Tham số điều hướng (Pure Pursuit)")
        cfg_layout = QGridLayout(config_box)

        cfg_layout.addWidget(QLabel("Tốc độ tiến (m/s):"), 0, 0)
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.1, 1.2)
        self.spin_speed.setSingleStep(0.05)
        self.spin_speed.setValue(0.36)
        cfg_layout.addWidget(self.spin_speed, 0, 1)

        cfg_layout.addWidget(QLabel("Lookahead (mm):"), 0, 2)
        self.spin_lookahead = QDoubleSpinBox()
        self.spin_lookahead.setRange(200.0, 1500.0)
        self.spin_lookahead.setSingleStep(50.0)
        self.spin_lookahead.setValue(500.0)
        cfg_layout.addWidget(self.spin_lookahead, 0, 3)

        cfg_layout.addWidget(QLabel("Tốc độ quay (rad/s):"), 1, 0)
        self.spin_turn = QDoubleSpinBox()
        self.spin_turn.setRange(0.2, 2.5)
        self.spin_turn.setSingleStep(0.1)
        self.spin_turn.setValue(1.0)
        cfg_layout.addWidget(self.spin_turn, 1, 1)

        cfg_layout.addWidget(QLabel("Bán kính góc (mm):"), 1, 2)
        self.spin_corner = QDoubleSpinBox()
        self.spin_corner.setRange(100.0, 1000.0)
        self.spin_corner.setSingleStep(50.0)
        self.spin_corner.setValue(250.0)
        cfg_layout.addWidget(self.spin_corner, 1, 3)

        self.chk_loop = QCheckBox("Lặp lại vòng kín liên tục")
        self.chk_no_robot = QCheckBox("Chạy thử không xe (--no-robot)")
        cfg_layout.addWidget(self.chk_loop, 2, 0, 1, 2)
        cfg_layout.addWidget(self.chk_no_robot, 2, 2, 1, 2)

        right_layout.addWidget(config_box)

        # 4. Điều khiển Pi
        ctrl_box = QGroupBox("🚀 Điều khiển & Vận hành Raspberry Pi")
        ctrl_layout = QVBoxLayout(ctrl_box)

        conn_grid = QGridLayout()
        conn_grid.addWidget(QLabel("Pi IP:"), 0, 0)
        self.txt_pi_ip = QLineEdit(DEFAULT_PI_IP)
        conn_grid.addWidget(self.txt_pi_ip, 0, 1)

        conn_grid.addWidget(QLabel("PC IP (Telemetry):"), 0, 2)
        self.txt_pc_ip = QLineEdit(self.detect_local_ip())
        conn_grid.addWidget(self.txt_pc_ip, 0, 3)

        ctrl_layout.addLayout(conn_grid)

        # Hàng nút điều khiển
        mode_btn_row = QHBoxLayout()

        self.btn_track_only = QPushButton("📡 BẬT ĐỊNH VỊ THỜI GIAN THỰC")
        self.btn_track_only.setFixedHeight(40)
        self.btn_track_only.setFont(QFont("Sans", 10, QFont.Bold))
        self.btn_track_only.setStyleSheet("background-color: #17a2b8; color: white; border-radius: 5px;")
        self.btn_track_only.clicked.connect(self.toggle_tracking_only)

        mode_btn_row.addWidget(self.btn_track_only)
        ctrl_layout.addLayout(mode_btn_row)

        action_row = QHBoxLayout()
        self.btn_start = QPushButton("▶️ START XE CHẠY LỘ TRÌNH")
        self.btn_start.setFixedHeight(45)
        self.btn_start.setFont(QFont("Sans", 11, QFont.Bold))
        self.btn_start.setStyleSheet("background-color: #28a745; color: white; border-radius: 5px;")
        self.btn_start.clicked.connect(self.start_car)

        self.btn_stop = QPushButton("🛑 DỪNG KHẨN CẤP (STOP)")
        self.btn_stop.setFixedHeight(45)
        self.btn_stop.setFont(QFont("Sans", 11, QFont.Bold))
        self.btn_stop.setStyleSheet("background-color: #dc3545; color: white; border-radius: 5px;")
        self.btn_stop.clicked.connect(self.stop_car)

        action_row.addWidget(self.btn_start)
        action_row.addWidget(self.btn_stop)
        ctrl_layout.addLayout(action_row)

        right_layout.addWidget(ctrl_box)

        # 5. Log Console
        log_box = QGroupBox("📜 Console Output (Pi)")
        log_layout = QVBoxLayout(log_box)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("background: #1e1e1e; color: #33ff33; font-family: monospace; font-size: 11px;")
        log_layout.addWidget(self.log_text)
        right_layout.addWidget(log_box)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        # Đăng ký sự kiện Click đồ thị
        self.canvas.mpl_connect("button_press_event", self.on_map_click)

        # Vẽ bản đồ ban đầu
        self.plot_map()

        # TỰ ĐỘNG BẬT ĐỊNH VỊ CNN-EKF NGAY KHI MỞ APP (sau 800ms)
        QTimer.singleShot(800, self.auto_start_tracking)

    def detect_local_ip(self) -> str:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("100.76.225.127", 22))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "100.68.95.86"

    # ── ĐỒ THỊ 2D & SỰ KIỆN CHUỘT ───────────────────────────────────────
    def on_map_click(self, event):
        if event.inaxes != self.ax:
            return
        if self.toolbar.mode != "":
            return

        x = round(float(event.xdata), 1)
        y = round(float(event.ydata), 1)

        if event.button == 1:  # Chuột trái: Thêm điểm
            self.waypoints.append((x, y))
            self.update_table()
            self.plot_map()
        elif event.button == 3:  # Chuột phải: Xóa điểm cuối
            if self.waypoints:
                self.waypoints.pop()
                self.update_table()
                self.plot_map()

    def add_manual_point(self):
        try:
            x_str = self.txt_input_x.text().strip()
            y_str = self.txt_input_y.text().strip()
            if not x_str or not y_str:
                QMessageBox.warning(self, "Lỗi", "Vui lòng nhập cả X và Y!")
                return
            x = float(x_str)
            y = float(y_str)
            self.waypoints.append((x, y))
            self.txt_input_x.clear()
            self.txt_input_y.clear()
            self.update_table()
            self.plot_map()
        except ValueError:
            QMessageBox.warning(self, "Lỗi", "Tọa độ X, Y phải là số thực hợp lệ!")

    def add_current_car_pos(self):
        if self.car_pos[0] is None:
            QMessageBox.information(self, "Chưa có vị trí xe", "Chưa nhận được vị trí xe từ CNN-EKF! Hãy bật 'BẬT ĐỊNH VỊ THỜI GIAN THỰC' trước.")
            return
        self.waypoints.insert(0, (round(self.car_pos[0], 1), round(self.car_pos[1], 1)))
        self.update_table()
        self.plot_map()

    def remove_selected_point(self):
        curr_row = self.table.currentRow()
        if 0 <= curr_row < len(self.waypoints):
            self.waypoints.pop(curr_row)
            self.update_table()
            self.plot_map()

    def clear_all_waypoints(self):
        self.waypoints.clear()
        self.update_table()
        self.plot_map()

    def update_table(self):
        self.table.setRowCount(len(self.waypoints))
        for i, (x, y) in enumerate(self.waypoints):
            tag = f"Start (WP0)" if i == 0 else (f"End (WP{i})" if i == len(self.waypoints) - 1 else f"WP{i}")
            item_stt = QTableWidgetItem(tag)
            item_stt.setTextAlignment(Qt.AlignCenter)
            item_x = QTableWidgetItem(f"{x:.1f}")
            item_x.setTextAlignment(Qt.AlignCenter)
            item_y = QTableWidgetItem(f"{y:.1f}")
            item_y.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(i, 0, item_stt)
            self.table.setItem(i, 1, item_x)
            self.table.setItem(i, 2, item_y)

    def plot_map(self):
        self.ax.clear()
        self.ax.set_title("UWB 2D Coordinate Space & Robot Path Plan", fontsize=12, fontweight="bold")
        self.ax.set_xlabel("X (mm)", fontsize=10)
        self.ax.set_ylabel("Y (mm)", fontsize=10)
        self.ax.grid(True, linestyle="--", alpha=0.6)

        # 1. Vẽ 4 UWB Anchors
        for aid, (ax, ay) in self.anchors.items():
            self.ax.scatter(ax, ay, c="red", marker="^", s=130, zorder=5)
            self.ax.text(ax + 80, ay + 80, f"{aid}\n({ax:.0f}, {ay:.0f})",
                         fontsize=8, fontweight="bold", color="darkred")

        # 2. Vẽ Lộ trình Waypoints do người dùng chọn
        if len(self.waypoints) > 0:
            pts = list(self.waypoints)
            if self.chk_loop.isChecked() and len(pts) >= 2:
                pts = pts + [pts[0]]
            wx = [p[0] for p in pts]
            wy = [p[1] for p in pts]

            self.ax.plot(wx, wy, "o--", color="#0055ff", linewidth=2, markersize=7, label="Planned Route", zorder=4)

            for i, (px, py) in enumerate(self.waypoints):
                lbl = f"WP0 (Start)" if i == 0 else (f"End" if i == len(self.waypoints) - 1 else f"WP{i}")
                self.ax.text(px + 60, py - 120, lbl, fontsize=9, fontweight="bold", color="#0033aa")

        # 3. Vẽ Vết di chuyển thực tế (CNN-EKF Trajectory History)
        if len(self.car_traj_history) > 1:
            hx = [p[0] for p in self.car_traj_history]
            hy = [p[1] for p in self.car_traj_history]
            self.ax.plot(hx, hy, "-", color="#28a745", linewidth=2.5, alpha=0.8, label="CNN-EKF Track", zorder=3)

        # 4. Vẽ Vị trí LSE thô (tím)
        if self.lse_pos[0] is not None:
            lx, ly = self.lse_pos
            self.ax.scatter(lx, ly, c="#ba68c8", marker="x", s=80, label="Raw LSE", zorder=5)

        # 5. Vẽ VỊ TRÍ XE HIỆN TẠI (CNN-EKF) và Mũi tên Yaw
        if self.car_pos[0] is not None:
            cx, cy = self.car_pos
            # Vòng tròn xe
            self.ax.scatter(cx, cy, c="#e67e22", marker="o", s=250, edgecolors="black", linewidths=2.0, label="Car (CNN-EKF)", zorder=7)

            # Mũi tên hướng Yaw của xe
            arrow_len = 500.0  # mm
            import math
            rad = math.radians(self.car_yaw)
            dx = arrow_len * math.cos(rad)
            dy = arrow_len * math.sin(rad)
            self.ax.arrow(cx, cy, dx, dy, head_width=140, head_length=160, fc="#d35400", ec="black", linewidth=1.5, zorder=8)
            self.ax.text(cx + 80, cy + 80, f"Xe: ({cx:.0f}, {cy:.0f})\nYaw: {self.car_yaw:.1f}°",
                         fontsize=9, fontweight="bold", color="#a04000", zorder=9)

        # Giới hạn trục tọa độ
        self.ax.set_xlim(-800, 11200)
        self.ax.set_ylim(-800, 7000)
        self.ax.set_aspect("equal", adjustable="box")
        handles, labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(handles, labels, loc="upper right", fontsize=8)
        self.canvas.draw()

    # ── TELEMETRY REALTIME ──────────────────────────────────────────────
    def on_telemetry(self, data: dict):
        x = data.get("x")
        y = data.get("y")
        yaw = data.get("yaw")
        if yaw is None:
            yaw = 0.0
        v = data.get("v")
        if v is None:
            v = 0.0
        status = data.get("nav_status", "")
        wp_idx = data.get("wp_idx", 0)
        dist = data.get("dist_to_wp")
        if dist is None:
            dist = 0.0
        lse_x = data.get("lse_x")
        lse_y = data.get("lse_y")

        if lse_x is not None and lse_y is not None:
            self.lse_pos = (lse_x, lse_y)
            self.lbl_telem_lse.setText(f"LSE Raw: X = {lse_x:6.1f} mm  |  Y = {lse_y:6.1f} mm")

        if x is not None and y is not None:
            # ── TÍNH GÓC HƯỚNG THEO CHUYỂN ĐỘNG THỰC TẾ ──
            # Nếu xe di chuyển (v > 0.05 m/s hoặc khoảng cách vị trí d > 120mm):
            # Tính hướng thực tế theo vector chuyển động: atan2(dy, dx)
            if self._prev_motion_pos is None:
                self._prev_motion_pos = (x, y)
            else:
                dx = x - self._prev_motion_pos[0]
                dy = y - self._prev_motion_pos[1]
                dist_moved = (dx**2 + dy**2)**0.5
                if dist_moved >= 120.0:  # Đã đi được > 12cm
                    import math
                    calc_yaw = math.degrees(math.atan2(dy, dx))
                    self._motion_yaw = calc_yaw
                    self._prev_motion_pos = (x, y)

            self.car_pos = (x, y)
            self.car_yaw = yaw  # 0 độ = Hướng thẳng theo trục +X
            self.car_v = v
            self.car_traj_history.append((x, y))
            if len(self.car_traj_history) > 3000:
                self.car_traj_history.pop(0)

            self.lbl_telem_pos.setText(f"CNN-EKF: X = {x:6.1f} mm  |  Y = {y:6.1f} mm")
            self.lbl_telem_motion.setText(f"Vận tốc V: {v:4.2f} m/s  |  Góc Yaw: {yaw:+5.1f}°")
            if "WP" in str(status) or dist > 0:
                self.lbl_telem_status.setText(f"WP{wp_idx} (d={dist/10:.0f}cm) [{status}]")
            else:
                self.lbl_telem_status.setText(f"[{status}] Đang theo dõi Realtime")

            # Đánh dấu cần vẽ lại (Render Timer 10Hz sẽ vẽ, chống giật UI)
            self._need_redraw = True

    def check_redraw(self):
        if self._need_redraw:
            self._need_redraw = False
            self.plot_map()

    def auto_start_tracking(self):
        if self.current_running_mode is None:
            self.append_log_sig.emit("🚀 Tự động kích hoạt CNN-EKF Realtime Tracking...\n")
            self.toggle_tracking_only()

    # ── BẬT / TẮT CHẾ ĐỘ CHỈ ĐỊNH VỊ (REALTIME TRACKING ONLY) ───────────
    def toggle_tracking_only(self):
        if self.current_running_mode == "TRACKING_ONLY":
            self.stop_car()
            return

        if self.pi_process is not None and self.pi_process.poll() is None:
            self.stop_car()
            time.sleep(0.5)

        pi_user = DEFAULT_PI_USER
        pi_ip = self.txt_pi_ip.text().strip()
        pc_ip = self.txt_pc_ip.text().strip()

        remote_cmd = (
            f"cd {DEFAULT_PI_DIR} && "
            f"python3 realtime_cnnekf.py "
            f"--ui-telemetry-host {pc_ip} "
            f"--ui-telemetry-port {LOCAL_TELEMETRY_PORT}"
        )

        ssh_cmd = [
            "ssh", "-tt", "-o", "ConnectTimeout=5",
            f"{pi_user}@{pi_ip}",
            remote_cmd
        ]

        self.current_running_mode = "TRACKING_ONLY"
        self.btn_track_only.setText("⏹️ DỪNG ĐỊNH VỊ THỜI GIAN THỰC")
        self.btn_track_only.setStyleSheet("background-color: #6c757d; color: white; border-radius: 5px;")
        # self.btn_start.setEnabled(False)  # Giữ nút Start luôn khả dụng

        self.append_log_sig.emit(f"📡 Bắt đầu kết nối CNN-EKF Realtime Tracking tới Pi ({pi_ip})...\n")
        self.start_ssh_process(ssh_cmd)

    # ── BẮT ĐẦU CHẠY AUTOPILOT THEO LỘ TRÌNH ĐÃ CHỌN ───────────────────
    def start_car(self):
        if len(self.waypoints) < 2:
            QMessageBox.warning(self, "Lộ trình chưa đủ điểm", "Vui lòng chọn ít nhất 2 Waypoints (Click chuột lên đồ thị hoặc nhập tay)!")
            return

        # Nếu đang ở chế độ định vị xe (tracking), tự động dừng để chuyển sang Autopilot
        if self.current_running_mode == "TRACKING_ONLY" or (self.pi_process is not None and self.pi_process.poll() is None):
            self.append_log_sig.emit("🔄 Đang chuyển từ Định vị sang Lộ trình Autopilot...\n")
            self.stop_car()
            time.sleep(0.6)

        wp_str = ";".join([f"{p[0]:.1f},{p[1]:.1f}" for p in self.waypoints])
        if self.chk_loop.isChecked():
            wp_str += f";{self.waypoints[0][0]:.1f},{self.waypoints[0][1]:.1f}"

        pi_user = DEFAULT_PI_USER
        pi_ip = self.txt_pi_ip.text().strip()
        pc_ip = self.txt_pc_ip.text().strip()

        speed = self.spin_speed.value()
        lookahead = self.spin_lookahead.value()
        turn_speed = self.spin_turn.value()
        corner_r = self.spin_corner.value()
        no_robot = "--no-robot" if self.chk_no_robot.isChecked() else ""
        loop_flag = "--loop" if self.chk_loop.isChecked() else ""

        yaw_flag = f"--initial-yaw {self.car_yaw:.2f}" if self.car_yaw is not None else ""
        remote_cmd = (
            f"cd {DEFAULT_PI_DIR} && "
            f"python3 autopilot_cnnekf.py "
            f"--waypoints '{wp_str}' "
            f"--ui-telemetry-host {pc_ip} "
            f"--ui-telemetry-port {LOCAL_TELEMETRY_PORT} "
            f"--speed {speed:.2f} "
            f"--lookahead {lookahead:.1f} "
            f"--turn-speed {turn_speed:.2f} "
            f"--corner-radius {corner_r:.1f} "
            f"{yaw_flag} {no_robot} {loop_flag}"
        )

        ssh_cmd = [
            "ssh", "-tt", "-o", "ConnectTimeout=5",
            f"{pi_user}@{pi_ip}",
            remote_cmd
        ]

        self.current_running_mode = "AUTOPILOT"
        self.car_traj_history.clear()
        self.log_text.clear()
        self.append_log_sig.emit(f"🚀 Bắt đầu Autopilot: xe sẽ chạy theo lộ trình đã vẽ!\n")

        # self.btn_start.setEnabled(False)  # Giữ nút Start luôn khả dụng
        self.btn_track_only.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.start_ssh_process(ssh_cmd)

    def start_ssh_process(self, ssh_cmd):
        def run_ssh():
            try:
                self.pi_process = subprocess.Popen(
                    ssh_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )
                for line in self.pi_process.stdout:
                    clean = line.replace("\r", "\n")
                    self.append_log_sig.emit(clean)
                self.pi_process.wait()
                rc = self.pi_process.returncode
                self.process_finished_sig.emit(rc)
            except Exception as e:
                self.append_log_sig.emit(f"❌ Lỗi thực thi SSH: {e}\n")
                self.process_finished_sig.emit(-1)

        self.ssh_thread = threading.Thread(target=run_ssh, daemon=True)
        self.ssh_thread.start()

    def stop_car(self):
        pi_user = DEFAULT_PI_USER
        pi_ip = self.txt_pi_ip.text().strip()

        self.append_log_sig.emit("\n⚠️ GỬI LỆNH DỪNG...")

        if self.pi_process and self.pi_process.poll() is None:
            try:
                self.pi_process.terminate()
            except Exception:
                pass

        # Dừng các tiến trình định vị / autopilot trên Pi và gửi lệnh stop motor
        stop_cmd = f"ssh {pi_user}@{pi_ip} 'pkill -2 -f autopilot_cnnekf.py || pkill -9 -f autopilot_cnnekf.py; pkill -2 -f realtime_cnnekf.py || pkill -9 -f realtime_cnnekf.py'"
        subprocess.run(stop_cmd, shell=True)

        self.current_running_mode = None
        self.btn_start.setEnabled(True)
        self.btn_track_only.setEnabled(True)
        self.btn_track_only.setText("📡 BẬT ĐỊNH VỊ THỜI GIAN THỰC")
        self.btn_track_only.setStyleSheet("background-color: #17a2b8; color: white; border-radius: 5px;")
        self.lbl_telem_status.setText("Trạng thái: ĐÃ DỪNG (STOPPED)")
        self.append_log_sig.emit("🛑 Đã dừng chương trình thành công.\n")

    def on_process_finished(self, rc):
        self.current_running_mode = None
        self.btn_start.setEnabled(True)
        self.btn_track_only.setEnabled(True)
        self.btn_track_only.setText("📡 BẬT ĐỊNH VỊ THỜI GIAN THỰC")
        self.btn_track_only.setStyleSheet("background-color: #17a2b8; color: white; border-radius: 5px;")
        self.append_log_sig.emit(f"\n[i] Tiến trình kết thúc (Code: {rc})\n")

    def closeEvent(self, event):
        self.telem.stop()
        if self.pi_process and self.pi_process.poll() is None:
            self.stop_car()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = AutopilotUI()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
