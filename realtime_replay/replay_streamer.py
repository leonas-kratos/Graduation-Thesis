#!/usr/bin/env python3
"""
replay_streamer.py
==================
Trình phát lại dữ liệu thực nghiệm (Real-time Replay Streamer):
  - Đọc file CSV thực nghiệm di chuyển (`Moving_Rectangle_Board_3and4.csv`, `Rectangle`, `Square`).
  - Tự động gom các bản tin từ 4 Anchor trong cùng một chu kỳ đo (Measurement Cycle ~ 20 Hz).
  - Điều khiển tốc độ phát:
      + Tần số mặc định 20 Hz (chu kỳ 50 ms).
      + Tùy chỉnh qua tham số `fps` (ví dụ 10, 20, 30 Hz) hoặc tốc độ nhân `speed_factor` (1x, 2x, 5x).
      + Chế độ Benchmark (`fps=0`): phát tốc độ tối đa không ngủ để kiểm tra hiệu năng tính toán.
"""

import time
from pathlib import Path
from typing import Generator, Dict, Any
import numpy as np
import pandas as pd


PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "MAX_NOISE", "range"]
CIR_COLS = [f"CIR{i}" for i in range(50)]
FEATURE_COLS = CIR_COLS + PHY_COLS  # 57 features


def parse_anchor_setup(setup_path: str) -> dict:
    """Đọc tọa độ các Anchor từ setup.txt."""
    anchors = {}
    path = Path(setup_path)
    if not path.exists():
        return {
            "0x1001": np.array([0.0, 0.0]),
            "0x1002": np.array([0.0, 5909.0]),
            "0x1003": np.array([10236.0, 5909.0]),
            "0x1004": np.array([10236.0, 0.0])
        }
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                aid_part, coord_part = line.split(":", 1)
                aid = aid_part.strip().lower()
                coords = [c.strip() for c in coord_part.split(",")]
                if len(coords) >= 2:
                    try:
                        x = float(coords[0])
                        y = float(coords[1])
                        anchors[aid] = np.array([x, y])
                    except ValueError:
                        continue
            elif "," in line:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    aid = parts[0].lower()
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        anchors[aid] = np.array([x, y])
                    except ValueError:
                        continue
    return anchors


class ReplayStreamer:
    """
    Bộ phát dữ liệu Replay mô phỏng thiết bị phần cứng UWB và Robot Odometry.
    """
    def __init__(self, csv_path: str, fps: float = 20.0, speed_factor: float = 1.0):
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file replay: {csv_path}")

        self.fps = fps
        self.speed_factor = speed_factor
        self.dt_target = (1.0 / fps) / speed_factor if fps > 0 else 0.0

        print(f"[*] Đang tải dữ liệu replay từ {self.csv_path.name} ...")
        self.df = pd.read_csv(self.csv_path)
        print(f"    -> Đã nạp {len(self.df):,} dòng log thực nghiệm.")

        # Gom các dòng thành các cycle
        self.cycles = self._group_into_cycles()
        print(f"    -> Tái tạo thành công {len(self.cycles):,} chu kỳ đo (Measurement Cycles).")

    def _group_into_cycles(self):
        """Gom các gói tin anchor liên tiếp thành từng chu kỳ đo 4-anchor."""
        cycles = []
        curr_ranges = {}
        curr_features = {}
        curr_v = 0.0
        curr_deg = 0.0
        curr_ts = 0.0

        for row_idx, row in self.df.iterrows():
            aid = str(row["anchor_id"]).strip().lower()

            if aid in curr_ranges and len(curr_ranges) >= 3:
                # Đã bắt đầu chu kỳ mới
                cycles.append({
                    "timestamp": curr_ts,
                    "robot_v": curr_v,
                    "robot_deg": curr_deg,
                    "ranges_2d": curr_ranges,
                    "features": curr_features
                })
                curr_ranges = {}
                curr_features = {}

            # Lưu thông tin odometry
            if pd.notnull(row.get("robot_V")):
                curr_v = float(row["robot_V"])
            if pd.notnull(row.get("robot_deg")):
                curr_deg = float(row["robot_deg"])
            if "timestamp" in row and pd.notnull(row["timestamp"]):
                curr_ts = str(row["timestamp"])

            # Lưu khoảng cách đo
            r_meas = float(row["range"]) if pd.notnull(row["range"]) else 0.0
            curr_ranges[aid] = r_meas

            # Trích xuất 57 đặc trưng
            feat = []
            for col in FEATURE_COLS:
                feat.append(float(row[col]) if col in row and pd.notnull(row[col]) else 0.0)
            curr_features[aid] = np.array(feat, dtype=np.float32)

        if curr_ranges:
            cycles.append({
                "timestamp": curr_ts,
                "robot_v": curr_v,
                "robot_deg": curr_deg,
                "ranges_2d": curr_ranges,
                "features": curr_features
            })
        return cycles

    def stream(self) -> Generator[Dict[str, Any], None, None]:
        """Generator phát từng chu kỳ theo nhịp thời gian thực."""
        n_total = len(self.cycles)
        t_prev = time.perf_counter()

        for idx, cycle in enumerate(self.cycles):
            cycle_data = {
                "cycle_idx": idx + 1,
                "total_cycles": n_total,
                "timestamp": cycle["timestamp"],
                "robot_v": cycle["robot_v"],
                "robot_deg": cycle["robot_deg"],
                "ranges_2d": cycle["ranges_2d"],
                "features": cycle["features"]
            }

            # Duy trì nhịp thời gian thực
            if self.dt_target > 0:
                elapsed = time.perf_counter() - t_prev
                sleep_dur = self.dt_target - elapsed
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
                t_prev = time.perf_counter()

            yield cycle_data
