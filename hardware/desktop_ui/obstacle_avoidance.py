"""
obstacle_avoidance.py
=====================
Module quản lý bản đồ vật cản và né tránh va chạm cho phòng 315G2.

Hỗ trợ 2 nguồn vật cản:
1. Danh sách box vật cản (bàn, bảng, tường...) từ obstacles_315G2.json
   (Người dùng có thể bật/tắt hoặc thêm bớt các box trên UI!).
2. Distance Map từ ảnh 315G2 (nếu có file dist_map_315G2.npz).

Khoảng cách an toàn d_safety = 50.0 mm (5 cm).
"""

import math
import os
import json
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import numpy as np

HERE = Path(__file__).resolve().parent

DEFAULT_SAFETY_DIST_MM = 50.0      # Ngưỡng an toàn tối thiểu: 50mm = 5cm
DEFAULT_INFLUENCE_DIST_MM = 200.0   # Bắt đầu đẩy né tránh khi cách vật cản 20cm

EXTENT_MM = [-1250.0, 11626.4, -1050.0, 6900.8]


class ObstacleManager:
    def __init__(self, json_path: Optional[str] = None, safety_dist_mm: float = DEFAULT_SAFETY_DIST_MM):
        self.safety_dist = float(safety_dist_mm)
        self.influence_dist = max(DEFAULT_INFLUENCE_DIST_MM, self.safety_dist + 100.0)
        self.obstacles: List[Dict] = []
        self.active_obstacles: List[Dict] = []

        # 1. Tìm và nạp obstacles_315G2.json
        json_paths_to_try = [
            json_path,
            str(HERE / "obstacles_315G2.json"),
            str(HERE.parent / "desktop_ui" / "obstacles_315G2.json"),
            str(HERE.parent / "pi_runtime" / "obstacles_315G2.json"),
            str(HERE.parent / "uwb_autopilot_ui" / "obstacles_315G2.json"),
            str(HERE.parent / "forPi" / "obstacles_315G2.json"),
            str(HERE.parent.parent / "hardware" / "desktop_ui" / "obstacles_315G2.json"),
            str(HERE.parent.parent / "hardware" / "pi_runtime" / "obstacles_315G2.json"),
            "/home/gialong-pi/uwb/uwb_robot_localization/leonas/CAR/bing/forPi/obstacles_315G2.json",
        ]
        for jp in json_paths_to_try:
            if jp and os.path.exists(jp):
                try:
                    with open(jp, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    for item in data:
                        item["enabled"] = item.get("enabled", True)
                    self.obstacles = data
                    break
                except Exception as e:
                    print(f"⚠️ Lỗi đọc file JSON vật cản {jp}: {e}")

        # Fallback nếu không có file: Bàn thí nghiệm trung tâm & bảng
        if not self.obstacles:
            self.obstacles = [
                {"name": "Bàn lớn trung tâm", "xmin": 1444.0, "ymin": 1936.0, "xmax": 5604.0, "ymax": 3176.0, "enabled": True},
                {"name": "Bảng gỗ", "xmin": 5634.0, "ymin": 1935.0, "xmax": 5721.0, "ymax": 2966.0, "enabled": True},
                {"name": "Dãy bàn dưới", "xmin": 1883.0, "ymin": 650.0, "xmax": 5406.0, "ymax": 1216.0, "enabled": True},
            ]

        self.update_active()

    def update_active(self):
        """Cập nhật danh sách vật cản đang được kích hoạt."""
        self.active_obstacles = [ob for ob in self.obstacles if ob.get("enabled", True)]

    @staticmethod
    def dist_point_to_box(px: float, py: float, xmin: float, ymin: float, xmax: float, ymax: float) -> Tuple[float, float, float]:
        """
        Tính khoảng cách từ (px, py) tới box [xmin, ymin, xmax, ymax].
        Trả về: (khoảng_cách_mm, nx, ny) vector đẩy từ mép vật cản ra ngoài.
        """
        cx = max(xmin, min(px, xmax))
        cy = max(ymin, min(py, ymax))

        dx = px - cx
        dy = py - cy
        dist = math.hypot(dx, dy)

        if dist < 1e-4:
            # Điểm nằm ngay trong lòng vật cản -> đẩy ra mép gần nhất
            d_left = abs(px - xmin)
            d_right = abs(xmax - px)
            d_bottom = abs(py - ymin)
            d_top = abs(ymax - py)
            min_e = min(d_left, d_right, d_bottom, d_top)
            if min_e == d_left:   return 0.0, -1.0, 0.0
            if min_e == d_right:  return 0.0, 1.0, 0.0
            if min_e == d_bottom: return 0.0, 0.0, -1.0
            return 0.0, 0.0, 1.0

        return dist, dx / dist, dy / dist

    def check_collision(self, px: float, py: float) -> Tuple[bool, float, Optional[Dict]]:
        """
        Kiểm tra va chạm với các box vật cản đang kích hoạt.
        Trả về: (is_critical, min_dist, closest_ob)
        """
        min_dist = float("inf")
        closest_ob = None

        for ob in self.active_obstacles:
            d, _, _ = self.dist_point_to_box(px, py, ob["xmin"], ob["ymin"], ob["xmax"], ob["ymax"])
            if d < min_dist:
                min_dist = d
                closest_ob = ob

        is_critical = (min_dist <= self.safety_dist)
        return is_critical, min_dist, closest_ob

    def compute_repulsive_force(self, px: float, py: float) -> Tuple[float, float, float]:
        """
        Sinh lực đẩy thế năng nhân tạo (APF) từ các box vật cản đang kích hoạt.
        Trả về: (fx, fy, min_dist)
        """
        fx_total = 0.0
        fy_total = 0.0
        min_d = float("inf")

        for ob in self.active_obstacles:
            d, nx, ny = self.dist_point_to_box(px, py, ob["xmin"], ob["ymin"], ob["xmax"], ob["ymax"])
            if d < min_d:
                min_d = d
            if d < self.influence_dist:
                # Đẩy mạnh hơn khi càng gần vật cản
                eff_d = max(d - self.safety_dist + 5.0, 1.0)
                mag = 300.0 * (1.0 / eff_d - 1.0 / self.influence_dist)
                fx_total += mag * nx
                fy_total += mag * ny

        return fx_total, fy_total, min_d
