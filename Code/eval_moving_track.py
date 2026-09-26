#!/usr/bin/env python3
"""
eval_moving_track.py
====================
Định vị và đánh giá quỹ đạo chuyển động thực tế (Moving) sử dụng dữ liệu UWB CIR:
  - Chiếu cự ly 3D về mặt phẳng 2D theo định lý Pythagoras: d_2D = sqrt(d_3D^2 - H^2)
    với độ cao anchor so với Tag H = 1200 mm.
  - Ba thuật toán định vị 2D:
      1) LSE (Least Squares Estimation / Multilateration phi tuyến Levenberg-Marquardt)
      2) KF  (Linear Kalman Filter - Constant Velocity model trên tọa độ LSE)
      3) EKF (Extended Kalman Filter - Tightly-coupled trực tiếp trên cự ly đo 2D)
  - Hỗ trợ đánh giá cả 2 kịch bản quỹ đạo:
      a) Straight (Đoạn thẳng 301 -> 6163 mm, Y = 789 mm)
      b) Rectangle / Square (Hình chữ nhật 2400 x 3618 mm, xuất phát từ (6163, 789) mm)
  - Tính toán đầy đủ MAE, RMSE, độ lệch chuẩn, phân vị 90% và sai số cực đại.
  - Xuất bảng tổng hợp CSV và 5 biểu đồ đồ thị chất lượng cao vào result/Moving/.
"""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def parse_setup_file(setup_path: Path):
    """
    Đọc file setup.txt để trích xuất tọa độ 4 anchor và thông tin quỹ đạo:
      - straight (đi thẳng)
      - square (2400 x 3618 mm, bắt đầu tại 6163, 789)
      - rectangle (8294 x 3609 mm, bắt đầu tại 301, 789)
    """
    anchors = {}
    straight_info = {
        "start": np.array([301.0, 789.0]),
        "end": np.array([6163.0, 789.0]),
        "y_const": 789.0
    }
    square_info = {
        "dim_x": 2400.0,
        "dim_y": 3618.0,
        "start": np.array([6163.0, 789.0]),
        "p1": np.array([6163.0, 789.0]),
        "p2": np.array([8563.0, 789.0]),
        "p3": np.array([8563.0, 4407.0]),
        "p4": np.array([6163.0, 4407.0])
    }
    rectangle_info = {
        "dim_x": 8294.0,
        "dim_y": 3609.0,
        "start": np.array([301.0, 789.0]),
        "p1": np.array([301.0, 789.0]),
        "p2": np.array([8595.0, 789.0]),
        "p3": np.array([8595.0, 4398.0]),
        "p4": np.array([301.0, 4398.0])
    }

    if not setup_path.exists():
        print(f"[CẢNH BÁO] Không tìm thấy file {setup_path}, sử dụng giá trị mặc định.")
        return {
            "0x1001": np.array([0.0, 0.0]),
            "0x1002": np.array([0.0, 5909.0]),
            "0x1003": np.array([10236.0, 5909.0]),
            "0x1004": np.array([10236.0, 0.0]),
        }, straight_info, square_info, rectangle_info

    with open(setup_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Parse anchor
            m_anchor = re.match(r"(0x[0-9a-fA-F]+)\s*:\s*([-\d.]+)\s*,\s*([-\d.]+)", line)
            if m_anchor:
                aid = m_anchor.group(1).lower()
                x = float(m_anchor.group(2))
                y = float(m_anchor.group(3))
                anchors[aid] = np.array([x, y], dtype=float)
                continue

            # Parse straight trajectory
            if "straight" in line.lower():
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", line)]
                if len(nums) >= 4:
                    straight_info["start"] = np.array([nums[0], nums[1]], dtype=float)
                    straight_info["end"] = np.array([nums[2], nums[3]], dtype=float)
                    straight_info["y_const"] = nums[1]
                elif len(nums) == 3:
                    straight_info["start"] = np.array([nums[0], nums[1]], dtype=float)
                    straight_info["end"] = np.array([nums[2], nums[1]], dtype=float)
                    straight_info["y_const"] = nums[1]

            # Parse rectangle (8294x3609)
            elif "rectangle" in line.lower():
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", line)]
                if len(nums) >= 4:
                    dim_x, dim_y = nums[0], nums[1]
                    sx, sy = nums[2], nums[3]
                    rectangle_info["dim_x"] = dim_x
                    rectangle_info["dim_y"] = dim_y
                    rectangle_info["start"] = np.array([sx, sy], dtype=float)
                    rectangle_info["p1"] = np.array([sx, sy], dtype=float)
                    rectangle_info["p2"] = np.array([sx + dim_x, sy], dtype=float)
                    rectangle_info["p3"] = np.array([sx + dim_x, sy + dim_y], dtype=float)
                    rectangle_info["p4"] = np.array([sx, sy + dim_y], dtype=float)

            # Parse square (2400x3618)
            elif "square" in line.lower():
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", line)]
                if len(nums) >= 4:
                    dim_x, dim_y = nums[0], nums[1]
                    sx, sy = nums[2], nums[3]
                    square_info["dim_x"] = dim_x
                    square_info["dim_y"] = dim_y
                    square_info["start"] = np.array([sx, sy], dtype=float)
                    square_info["p1"] = np.array([sx, sy], dtype=float)
                    square_info["p2"] = np.array([sx + dim_x, sy], dtype=float)
                    square_info["p3"] = np.array([sx + dim_x, sy + dim_y], dtype=float)
                    square_info["p4"] = np.array([sx, sy + dim_y], dtype=float)

    return anchors, straight_info, square_info, rectangle_info


def load_and_project_data(csv_path: Path, anchors: dict, anchor_height: float = 1200.0):
    """
    Đọc file CSV và chiếu khoảng cách đo 3D về 2D bằng định lý Pythagoras:
        d_2D = sqrt(max(0, d_3D^2 - H^2))
    Gom theo từng chu kỳ đo 4 anchor.
    """
    print(f"[*] Đang tải dữ liệu: {csv_path.name}")
    print(f"[*] Chiếu Pythagoras về mặt phẳng 2D với độ cao Anchor H = {anchor_height:.1f} mm")

    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["anchor_id"] = df["anchor_id"].str.lower()

    anchor_keys = sorted(list(anchors.keys()))

    cycles = []
    current_ranges = {}
    current_ranges_3d = {}
    last_v = np.nan
    last_deg = np.nan

    for idx, row in df.iterrows():
        aid = row["anchor_id"]
        if aid not in anchors:
            continue

        r3d = float(row["range"])
        r2d_sq = r3d**2 - anchor_height**2
        r2d = np.sqrt(max(10.0, r2d_sq))

        current_ranges[aid] = r2d
        current_ranges_3d[aid] = r3d

        if pd.notnull(row.get("robot_V")):
            last_v = float(row["robot_V"])
        if pd.notnull(row.get("robot_deg")):
            last_deg = float(row["robot_deg"])

        if len(current_ranges) == len(anchor_keys):
            cycle_data = {
                "timestamp": row["timestamp"],
                "dt": row["dt"],
                "robot_V": last_v,
                "robot_deg": last_deg,
                "row_idx": idx,
                "ranges_2d": {k: current_ranges[k] for k in anchor_keys},
                "ranges_3d": {k: current_ranges_3d[k] for k in anchor_keys}
            }
            cycles.append(cycle_data)
            current_ranges = {}
            current_ranges_3d = {}

    print(f"[*] Tổng số chu kỳ đo đầy đủ ({len(anchor_keys)} anchors): {len(cycles)} chu kỳ")
    return cycles, anchor_keys


# ===========================================================================
# 1. THUẬT TOÁN ĐỊNH VỊ LSE (Least Squares Estimation)
# ===========================================================================
def solve_linear_lse(anchor_keys, anchors, ranges_2d):
    """Ước lượng khởi tạo bằng Multilateration tuyến tính."""
    ref_key = anchor_keys[0]
    p1 = anchors[ref_key]
    d1 = ranges_2d[ref_key]

    A = []
    b = []
    for k in anchor_keys[1:]:
        pi = anchors[k]
        di = ranges_2d[k]
        A.append([2 * (pi[0] - p1[0]), 2 * (pi[1] - p1[1])])
        bi = (d1**2 - di**2) + (pi[0]**2 + pi[1]**2) - (p1[0]**2 + p1[1]**2)
        b.append(bi)

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return sol
    except Exception:
        return np.array([5000.0, 2000.0])


def run_lse(cycles, anchor_keys, anchors):
    """Giải vị trí 2D bằng phi tuyến Least Squares (Levenberg-Marquardt)."""
    positions = []
    prev_pos = None

    for c in cycles:
        r2d = c["ranges_2d"]
        if prev_pos is None:
            init_pos = solve_linear_lse(anchor_keys, anchors, r2d)
        else:
            init_pos = prev_pos

        def residuals(p):
            return [np.linalg.norm(p - anchors[k]) - r2d[k] for k in anchor_keys]

        res = least_squares(residuals, init_pos, method="lm", max_nfev=50)
        p_est = res.x
        positions.append(p_est)
        prev_pos = p_est

    return np.array(positions)


# ===========================================================================
# 2. THUẬT TOÁN BỘ LỌC KALMAN TUYẾN TÍNH (KF)
# ===========================================================================
def run_kf(cycles, lse_positions, sigma_a=400.0, sigma_meas=180.0):
    """Bộ lọc Kalman tuyến tính (Constant Velocity model) trên chuỗi vị trí LSE."""
    N = len(cycles)
    kf_positions = []
    kf_velocities = []

    x0, y0 = lse_positions[0]
    state = np.array([x0, y0, 0.0, 0.0], dtype=float)
    P = np.diag([500.0**2, 500.0**2, 200.0**2, 200.0**2])
    R = np.eye(2) * (sigma_meas**2)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    I4 = np.eye(4)

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5:
                dt = 0.05
        else:
            dt = 0.05

        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])
        Q = (sigma_a**2) * np.array([
            [dt**4 / 4.0, 0.0, dt**3 / 2.0, 0.0],
            [0.0, dt**4 / 4.0, 0.0, dt**3 / 2.0],
            [dt**3 / 2.0, 0.0, dt**2, 0.0],
            [0.0, dt**3 / 2.0, 0.0, dt**2]
        ])

        state = F @ state
        P = F @ P @ F.T + Q

        z = lse_positions[k]
        y_innov = z - H @ state
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        state = state + K @ y_innov
        P = (I4 - K @ H) @ P @ (I4 - K @ H).T + K @ R @ K.T

        kf_positions.append(state[:2].copy())
        kf_velocities.append(state[2:].copy())

    return np.array(kf_positions), np.array(kf_velocities)


# ===========================================================================
# 3. THUẬT TOÁN BỘ LỌC KALMAN MỞ RỘNG (EKF)
# ===========================================================================
def run_ekf(cycles, anchor_keys, anchors, lse_positions, sigma_a=400.0, sigma_range=120.0):
    """Bộ lọc Kalman mở rộng (EKF) ghép chặt (tightly-coupled) trên cự ly đo 2D."""
    N = len(cycles)
    M = len(anchor_keys)
    ekf_positions = []
    ekf_velocities = []

    x0, y0 = lse_positions[0]
    state = np.array([x0, y0, 0.0, 0.0], dtype=float)
    P = np.diag([500.0**2, 500.0**2, 200.0**2, 200.0**2])
    R = np.eye(M) * (sigma_range**2)
    I4 = np.eye(4)

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5:
                dt = 0.05
        else:
            dt = 0.05

        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])
        Q = (sigma_a**2) * np.array([
            [dt**4 / 4.0, 0.0, dt**3 / 2.0, 0.0],
            [0.0, dt**4 / 4.0, 0.0, dt**3 / 2.0],
            [dt**3 / 2.0, 0.0, dt**2, 0.0],
            [0.0, dt**3 / 2.0, 0.0, dt**2]
        ])

        state = F @ state
        P = F @ P @ F.T + Q

        z = np.array([cycles[k]["ranges_2d"][aid] for aid in anchor_keys])

        h = np.zeros(M)
        H_jac = np.zeros((M, 4))
        for i, aid in enumerate(anchor_keys):
            pa = anchors[aid]
            dx = state[0] - pa[0]
            dy = state[1] - pa[1]
            dist = np.sqrt(dx**2 + dy**2) + 1e-6
            h[i] = dist
            H_jac[i, 0] = dx / dist
            H_jac[i, 1] = dy / dist

        y_innov = z - h
        S = H_jac @ P @ H_jac.T + R
        K = P @ H_jac.T @ np.linalg.inv(S)

        state = state + K @ y_innov
        P = (I4 - K @ H_jac) @ P @ (I4 - K @ H_jac).T + K @ R @ K.T

        ekf_positions.append(state[:2].copy())
        ekf_velocities.append(state[2:].copy())

    return np.array(ekf_positions), np.array(ekf_velocities)


# ===========================================================================
# 4. TÍNH TOÁN SAI SỐ (MAE, RMSE, THỐNG KÊ CHI TIẾT)
# ===========================================================================
def calculate_metrics_dict(errors):
    """Tính các chỉ số thống kê từ vector sai số."""
    errors = np.asarray(errors)
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "Std": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        "Median": float(np.median(np.abs(errors))),
        "Max": float(np.max(np.abs(errors))),
        "P90": float(np.percentile(np.abs(errors), 90)),
        "Count": len(errors)
    }


def evaluate_straight(cycles, lse_pos, kf_pos, ekf_pos, traj_info):
    """Đánh giá kịch bản chạy thẳng (Straight)."""
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])

    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx = np.where(straight_mask)[0]
    if len(straight_idx) == 0:
        straight_idx = np.arange(N)

    idx_start, idx_end = straight_idx[0], straight_idx[-1]
    print(f"[*] Đoạn đi thẳng từ chu kỳ {idx_start} đến {idx_end} ({len(straight_idx)} chu kỳ)")

    dt_arr = np.zeros(N)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        dt_arr[k] = d if (0 < d < 0.5) else 0.05

    s_encoder = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)

    p_start = traj_info["start"]
    p_end = traj_info["end"]
    gt_x = p_start[0] + s_norm * (p_end[0] - p_start[0])
    gt_y = np.full_like(gt_x, traj_info["y_const"])
    gt_trajectory = np.column_stack([gt_x, gt_y])

    methods = {"LSE": lse_pos[straight_idx], "KF": kf_pos[straight_idx], "EKF": ekf_pos[straight_idx]}
    records = []

    for name, pos in methods.items():
        err_2d = np.linalg.norm(pos - gt_trajectory, axis=1)
        m_2d = calculate_metrics_dict(err_2d)
        records.append({
            "Method": name,
            "Metric": "2D Position Error",
            "Reference": f"Ground Truth ({int(p_start[0])}->{int(p_end[0])}mm, Y={int(traj_info['y_const'])}mm)",
            "MAE_mm": m_2d["MAE"], "RMSE_mm": m_2d["RMSE"],
            "MAE_cm": m_2d["MAE"] / 10.0, "RMSE_cm": m_2d["RMSE"] / 10.0,
            "Std_mm": m_2d["Std"], "Median_mm": m_2d["Median"],
            "Max_mm": m_2d["Max"], "P90_mm": m_2d["P90"]
        })

        err_y = pos[:, 1] - traj_info["y_const"]
        m_y = calculate_metrics_dict(err_y)
        records.append({
            "Method": name,
            "Metric": "Cross-Track Error (Y-axis)",
            "Reference": f"Đường thẳng Y = {int(traj_info['y_const'])} mm",
            "MAE_mm": m_y["MAE"], "RMSE_mm": m_y["RMSE"],
            "MAE_cm": m_y["MAE"] / 10.0, "RMSE_cm": m_y["RMSE"] / 10.0,
            "Std_mm": m_y["Std"], "Median_mm": m_y["Median"],
            "Max_mm": m_y["Max"], "P90_mm": m_y["P90"]
        })

        err_x = pos[:, 0] - gt_x
        m_x = calculate_metrics_dict(err_x)
        records.append({
            "Method": name,
            "Metric": "In-Line Error (X-axis)",
            "Reference": f"Tọa độ X ({int(p_start[0])} -> {int(p_end[0])} mm)",
            "MAE_mm": m_x["MAE"], "RMSE_mm": m_x["RMSE"],
            "MAE_cm": m_x["MAE"] / 10.0, "RMSE_cm": m_x["RMSE"] / 10.0,
            "Std_mm": m_x["Std"], "Median_mm": m_x["Median"],
            "Max_mm": m_x["Max"], "P90_mm": m_x["P90"]
        })

    return pd.DataFrame(records), straight_idx, gt_trajectory


def evaluate_rectangle(cycles, lse_pos, kf_pos, ekf_pos, square_info):
    """
    Đánh giá kịch bản quỹ đạo hình chữ nhật (Rectangle / Square loop 2400 x 3618 mm).
    Bốn đỉnh:
      P1 = (6163, 789)
      P2 = (8563, 789)    (Edge 1: tiến 2400mm theo +X)
      P3 = (8563, 4407)   (Edge 2: tiến 3618mm theo +Y)
      P4 = (6163, 4407)   (Edge 3: tiến 2400mm theo -X)
      -> về P1            (Edge 4: tiến 3618mm theo -Y)
    """
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])

    dt_arr = np.zeros(N)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        dt_arr[k] = d if (0 < d < 0.5) else 0.05

    P1 = square_info["p1"]
    P2 = square_info["p2"]
    P3 = square_info["p3"]
    P4 = square_info["p4"]

    # Phân đoạn 4 cạnh dựa vào góc lái deg và vận tốc v
    idx_e1 = np.where((np.abs(deg_arr) < 25) & (v_arr > 15))[0]
    idx_e2 = np.where((deg_arr < -55) & (deg_arr > -125) & (v_arr > 15))[0]
    idx_e3 = np.where((np.abs(deg_arr) > 145) & (v_arr > 15))[0]
    idx_e4 = np.where((deg_arr > 55) & (deg_arr < 125) & (v_arr > 15))[0]

    e1_start, e1_end = idx_e1[0], idx_e1[-1]
    e2_start, e2_end = idx_e2[0], idx_e2[-1]
    e3_start, e3_end = idx_e3[0], idx_e3[-1]
    e4_start, e4_end = idx_e4[0], idx_e4[-1]

    loop_start = e1_start
    loop_end = e4_end
    loop_idx = np.arange(loop_start, loop_end + 1)
    print(f"[*] Quỹ đạo hình chữ nhật từ chu kỳ {loop_start} đến {loop_end} ({len(loop_idx)} chu kỳ)")

    # Xây dựng vector Ground Truth P_gt(t) theo từng cạnh
    gt = np.zeros((N, 2))
    gt[:loop_start] = P1

    # Cạnh 1: P1 -> P2
    s1 = np.cumsum(v_arr[e1_start:e1_end + 1] * dt_arr[e1_start:e1_end + 1])
    s1_norm = (s1 - s1[0]) / (s1[-1] - s1[0] + 1e-9)
    for i, idx in enumerate(range(e1_start, e1_end + 1)):
        gt[idx] = P1 + s1_norm[i] * (P2 - P1)
    # Rẽ 1 tại góc P2
    gt[e1_end + 1:e2_start] = P2

    # Cạnh 2: P2 -> P3
    s2 = np.cumsum(v_arr[e2_start:e2_end + 1] * dt_arr[e2_start:e2_end + 1])
    s2_norm = (s2 - s2[0]) / (s2[-1] - s2[0] + 1e-9)
    for i, idx in enumerate(range(e2_start, e2_end + 1)):
        gt[idx] = P2 + s2_norm[i] * (P3 - P2)
    # Rẽ 2 tại góc P3
    gt[e2_end + 1:e3_start] = P3

    # Cạnh 3: P3 -> P4
    s3 = np.cumsum(v_arr[e3_start:e3_end + 1] * dt_arr[e3_start:e3_end + 1])
    s3_norm = (s3 - s3[0]) / (s3[-1] - s3[0] + 1e-9)
    for i, idx in enumerate(range(e3_start, e3_end + 1)):
        gt[idx] = P3 + s3_norm[i] * (P4 - P3)
    # Rẽ 3 tại góc P4
    gt[e3_end + 1:e4_start] = P4

    # Cạnh 4: P4 -> P1
    s4 = np.cumsum(v_arr[e4_start:e4_end + 1] * dt_arr[e4_start:e4_end + 1])
    s4_norm = (s4 - s4[0]) / (s4[-1] - s4[0] + 1e-9)
    for i, idx in enumerate(range(e4_start, e4_end + 1)):
        gt[idx] = P4 + s4_norm[i] * (P1 - P4)
    gt[e4_end + 1:] = P1

    gt_trajectory = gt[loop_idx]

    # Hàm tính khoảng cách vuông góc từ điểm p tới chu vi hình chữ nhật (Contour Error)
    def dist_to_rect(p):
        x, y = p[0], p[1]
        x_min, x_max = min(P1[0], P2[0]), max(P1[0], P2[0])
        y_min, y_max = min(P1[1], P3[1]), max(P1[1], P3[1])

        d_bottom = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_min)**2)
        d_top = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_max)**2)
        d_left = np.sqrt((x - x_min)**2 + (y - np.clip(y, y_min, y_max))**2)
        d_right = np.sqrt((x - x_max)**2 + (y - np.clip(y, y_min, y_max))**2)
        return min(d_bottom, d_top, d_left, d_right)

    methods = {"LSE": lse_pos, "KF": kf_pos, "EKF": ekf_pos}
    records = []

    for name, pos_all in methods.items():
        pos_loop = pos_all[loop_idx]

        dim_x = int(square_info["dim_x"])
        dim_y = int(square_info["dim_y"])
        perim_m = 2.0 * (dim_x + dim_y) / 1000.0

        # 1. Toàn bộ quỹ đạo 2D (Point-to-Point Euclidean Error)
        err_2d = np.linalg.norm(pos_loop - gt_trajectory, axis=1)
        m_2d = calculate_metrics_dict(err_2d)
        records.append({
            "Method": name,
            "Metric": "2D Trajectory Error (Full Loop)",
            "Reference": f"Hình chữ nhật {dim_x}x{dim_y} mm (Tổng {perim_m:.1f}m)",
            "MAE_mm": m_2d["MAE"], "RMSE_mm": m_2d["RMSE"],
            "MAE_cm": m_2d["MAE"] / 10.0, "RMSE_cm": m_2d["RMSE"] / 10.0,
            "Std_mm": m_2d["Std"], "Median_mm": m_2d["Median"],
            "Max_mm": m_2d["Max"], "P90_mm": m_2d["P90"]
        })

        # 2. Sai số hình học tới biên hình chữ nhật (Contour / Cross-Track Error)
        err_contour = [dist_to_rect(p) for p in pos_loop]
        m_contour = calculate_metrics_dict(err_contour)
        records.append({
            "Method": name,
            "Metric": "Contour Distance Error (to Perimeter)",
            "Reference": f"Biên hình chữ nhật {dim_x} x {dim_y} mm",
            "MAE_mm": m_contour["MAE"], "RMSE_mm": m_contour["RMSE"],
            "MAE_cm": m_contour["MAE"] / 10.0, "RMSE_cm": m_contour["RMSE"] / 10.0,
            "Std_mm": m_contour["Std"], "Median_mm": m_contour["Median"],
            "Max_mm": m_contour["Max"], "P90_mm": m_contour["P90"]
        })

        # 3. Đánh giá riêng từng cạnh
        edge_slices = [
            (f"Cạnh 1 (Tiến {dim_x}mm, Y={int(P1[1])})", range(e1_start, e1_end + 1)),
            (f"Cạnh 2 (Tiến {dim_y}mm, X={int(P2[0])})", range(e2_start, e2_end + 1)),
            (f"Cạnh 3 (Tiến {dim_x}mm, Y={int(P3[1])})", range(e3_start, e3_end + 1)),
            (f"Cạnh 4 (Tiến {dim_y}mm, X={int(P4[0])})", range(e4_start, e4_end + 1)),
        ]
        for edge_name, r_slice in edge_slices:
            idx_sub = np.array(list(r_slice))
            err_sub = np.linalg.norm(pos_all[idx_sub] - gt[idx_sub], axis=1)
            m_sub = calculate_metrics_dict(err_sub)
            records.append({
                "Method": name,
                "Metric": f"2D Error - {edge_name}",
                "Reference": edge_name,
                "MAE_mm": m_sub["MAE"], "RMSE_mm": m_sub["RMSE"],
                "MAE_cm": m_sub["MAE"] / 10.0, "RMSE_cm": m_sub["RMSE"] / 10.0,
                "Std_mm": m_sub["Std"], "Median_mm": m_sub["Median"],
                "Max_mm": m_sub["Max"], "P90_mm": m_sub["P90"]
            })

    return pd.DataFrame(records), loop_idx, gt_trajectory, (P1, P2, P3, P4)


# ===========================================================================
# 5. VẼ ĐỒ THỊ TRỰC QUAN HÓA (Matplotlib 300 DPI)
# ===========================================================================
def plot_results(output_dir: Path, anchors: dict, cycles,
                 eval_idx, lse_pos, kf_pos, ekf_pos, gt_trajectory,
                 mode="straight", rect_corners=None):
    """
    Xuất các đồ thị đánh giá quỹ đạo và sai số chất lượng cao vào output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    t_start = cycles[eval_idx[0]]["dt"]
    time_eval = np.array([(cycles[i]["dt"] - t_start).total_seconds() for i in eval_idx])

    lse_eval = lse_pos[eval_idx]
    kf_eval = kf_pos[eval_idx]
    ekf_eval = ekf_pos[eval_idx]

    # -----------------------------------------------------------------------
    # Hình 1: Quỹ đạo 2D trên mặt phẳng phòng thí nghiệm
    # -----------------------------------------------------------------------
    plt.figure(figsize=(12, 7), dpi=300)
    ax = plt.subplot(1, 1, 1)

    # Biên phòng
    ax.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0], "k--", alpha=0.3, label="Biên phòng (10.2m x 5.9m)")

    # Các Anchor
    for aid, pos in anchors.items():
        ax.scatter(pos[0], pos[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
        ax.text(pos[0] + 120, pos[1] + 100, f"{aid.upper()}\n({int(pos[0])}, {int(pos[1])})",
                fontsize=9, weight="bold", color="darkred")

    # Ground Truth
    if mode == "straight":
        ax.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], "k-", linewidth=3.2,
                label=f"Ground Truth (301 -> 6163 mm, Y = 789 mm)", zorder=4)
        title_str = "So sánh quỹ đạo định vị 2D đi thẳng giữa LSE, KF và EKF (Phòng 315-G2)"
    else:
        P1, P2, P3, P4 = rect_corners
        rect_x = [P1[0], P2[0], P3[0], P4[0], P1[0]]
        rect_y = [P1[1], P2[1], P3[1], P4[1], P1[1]]
        dim_x = int(abs(P2[0] - P1[0]))
        dim_y = int(abs(P3[1] - P2[1]))
        ax.plot(rect_x, rect_y, "k-", linewidth=3.2,
                label=f"Ground Truth hình chữ nhật ({dim_x} x {dim_y} mm)", zorder=4)
        for i, (px, py) in enumerate([P1, P2, P3, P4], 1):
            ax.scatter(px, py, color="black", s=60, zorder=6)
            ax.text(px + 80, py + 80, f"P{i}({int(px)},{int(py)})", fontsize=9, weight="bold")
        title_str = f"So sánh quỹ đạo hình chữ nhật 2D ({dim_x} x {dim_y} mm) giữa LSE, KF và EKF"

    # Vẽ ước lượng
    ax.plot(lse_eval[:, 0], lse_eval[:, 1], color="#1f77b4", linestyle="-", alpha=0.5, linewidth=1.5, label="LSE (Raw Multilateration)")
    ax.plot(kf_eval[:, 0], kf_eval[:, 1], color="#2ca02c", linestyle="-", linewidth=2.2, label="KF (Linear Kalman Filter)")
    ax.plot(ekf_eval[:, 0], ekf_eval[:, 1], color="#ff7f0e", linestyle="-", linewidth=2.2, label="EKF (Extended Kalman Filter)")

    ax.set_title(title_str, fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("Tọa độ X (mm)", fontsize=12)
    ax.set_ylabel("Tọa độ Y (mm)", fontsize=12)
    ax.set_xlim(-500, 11000)
    ax.set_ylim(-500, 6500)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_2d_comparison.png", dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Hình 2: Quỹ đạo theo thời gian X(t) và Y(t)
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=300, sharex=True)

    # Subplot X(t)
    ax1.plot(time_eval, gt_trajectory[:, 0], "k-", linewidth=2.5, label="Ground Truth X(t)")
    ax1.plot(time_eval, lse_eval[:, 0], color="#1f77b4", alpha=0.5, linewidth=1.2, label="LSE")
    ax1.plot(time_eval, kf_eval[:, 0], color="#2ca02c", linewidth=2.0, label="KF")
    ax1.plot(time_eval, ekf_eval[:, 0], color="#ff7f0e", linewidth=2.0, label="EKF")
    ax1.set_ylabel("Tọa độ X (mm)", fontsize=11)
    ax1.set_title("Quá trình bám tọa độ X và Y theo thời gian", fontsize=13, weight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")

    # Subplot Y(t)
    ax2.plot(time_eval, gt_trajectory[:, 1], "k-", linewidth=2.5, label="Ground Truth Y(t)")
    ax2.plot(time_eval, lse_eval[:, 1], color="#1f77b4", alpha=0.5, linewidth=1.2, label="LSE")
    ax2.plot(time_eval, kf_eval[:, 1], color="#2ca02c", linewidth=2.0, label="KF")
    ax2.plot(time_eval, ekf_eval[:, 1], color="#ff7f0e", linewidth=2.0, label="EKF")
    ax2.set_xlabel("Thời gian (giây)", fontsize=11)
    ax2.set_ylabel("Tọa độ Y (mm)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_dir / "tracking_xy_time.png", dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Hình 3: Sai số theo thời gian (2D Error)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(11, 6), dpi=300)
    err_2d_lse = np.linalg.norm(lse_eval - gt_trajectory, axis=1)
    err_2d_kf = np.linalg.norm(kf_eval - gt_trajectory, axis=1)
    err_2d_ekf = np.linalg.norm(ekf_eval - gt_trajectory, axis=1)

    plt.plot(time_eval, err_2d_lse, color="#1f77b4", alpha=0.5, label="LSE")
    plt.plot(time_eval, err_2d_kf, color="#2ca02c", linewidth=2.0, label="KF")
    plt.plot(time_eval, err_2d_ekf, color="#ff7f0e", linewidth=2.0, label="EKF")
    plt.xlabel("Thời gian (giây)", fontsize=11)
    plt.ylabel("Sai số khoảng cách 2D (mm)", fontsize=11)
    plt.title("Biến thiên sai số vị trí 2D theo thời gian", fontsize=13, weight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "error_over_time.png", dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Hình 4: Hàm phân bố tích lũy sai số (CDF)
    # -----------------------------------------------------------------------
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err, col in [("LSE", err_2d_lse, "#1f77b4"),
                           ("KF", err_2d_kf, "#2ca02c"),
                           ("EKF", err_2d_ekf, "#ff7f0e")]:
        sorted_err = np.sort(err)
        cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
        plt.plot(sorted_err, cdf,
                 label=f"{name} (Trung vị = {np.median(err):.1f} mm, RMSE = {np.sqrt(np.mean(err**2)):.1f} mm)",
                 color=col, linewidth=2.2)

    plt.title("Hàm phân bố tích lũy sai số vị trí 2D (CDF)", fontsize=13, weight="bold", pad=10)
    plt.xlabel("Sai số 2D (mm)", fontsize=11)
    plt.ylabel("Xác suất tích lũy P(Error <= x)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "error_cdf_distribution.png", dpi=300)
    plt.close()

    # -----------------------------------------------------------------------
    # Hình 5: Biểu đồ cột so sánh MAE và RMSE
    # -----------------------------------------------------------------------
    plt.figure(figsize=(10, 6), dpi=300)
    labels = ["LSE", "KF", "EKF"]
    mae_vals = [np.mean(err_2d_lse), np.mean(err_2d_kf), np.mean(err_2d_ekf)]
    rmse_vals = [np.sqrt(np.mean(err_2d_lse**2)), np.sqrt(np.mean(err_2d_kf**2)), np.sqrt(np.mean(err_2d_ekf**2))]

    x = np.arange(len(labels))
    width = 0.35

    rects1 = plt.bar(x - width / 2, mae_vals, width, label="MAE (mm)", color="#3498db", edgecolor="black")
    rects2 = plt.bar(x + width / 2, rmse_vals, width, label="RMSE (mm)", color="#e74c3c", edgecolor="black")

    plt.ylabel("Sai số 2D (mm)", fontsize=11)
    plt.title(f"So sánh định lượng MAE và RMSE vị trí 2D ({mode.capitalize()} Trajectory)", fontsize=13, weight="bold", pad=12)
    plt.xticks(x, labels, fontsize=11, weight="bold")
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend(loc="upper right")

    for rect in rects1:
        h = rect.get_height()
        plt.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
    for rect in rects2:
        h = rect.get_height()
        plt.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / "metrics_bar_chart.png", dpi=300)
    plt.close()

    print(f"[*] Đã xuất thành công 5 biểu đồ vào thư mục: {output_dir}")


# ===========================================================================
# 6. MAIN PIPELINE
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Chạy thử nghiệm định vị LSE, KF, EKF trên dữ liệu Moving")
    parser.add_argument("--data", type=str, default=None,
                        help="Đường dẫn file CSV dữ liệu di chuyển (mặc định tự động nhận diện)")
    parser.add_argument("--setup", type=str, default="Data/Moving/setup.txt",
                        help="Đường dẫn file cấu hình tọa độ anchor và đường đi")
    parser.add_argument("--out-dir", type=str, default="result/Moving",
                        help="Thư mục lưu kết quả CSV và biểu đồ")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "straight", "square", "rectangle", "all"],
                        help="Chế độ đánh giá: 'straight', 'square'/'rectangle', hoặc 'all' để chạy cả hai")
    parser.add_argument("--anchor-height", "-H", type=float, default=1200.0,
                        help="Độ cao của các anchor so với Tag (mm) để chiếu Pythagoras về 2D (mặc định 1200mm)")
    parser.add_argument("--sigma-a", type=float, default=500.0,
                        help="Độ lệch chuẩn gia tốc nhiễu mô hình (mm/s^2)")
    parser.add_argument("--sigma-meas", type=float, default=180.0,
                        help="Độ lệch chuẩn nhiễu đo vị trí KF (mm)")
    parser.add_argument("--sigma-range", type=float, default=120.0,
                        help="Độ lệch chuẩn nhiễu đo cự ly EKF (mm)")

    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent.parent

    setup_path = Path(args.setup)
    if not setup_path.is_absolute():
        setup_path = base_dir / setup_path

    base_out_dir = Path(args.out_dir)
    if not base_out_dir.is_absolute():
        base_out_dir = base_dir / base_out_dir
    base_out_dir.mkdir(parents=True, exist_ok=True)

    anchors, straight_info, square_info, rectangle_info = parse_setup_file(setup_path)

    print("=" * 76)
    print("      CHƯƠNG TRÌNH ĐỊNH VỊ 2D & ĐÁNH GIÁ QUỸ ĐẠO: LSE, KF, EKF")
    print("=" * 76)
    print(f"[*] Tọa độ các Anchor:")
    for k, v in anchors.items():
        print(f"    - {k}: X = {v[0]:.1f} mm, Y = {v[1]:.1f} mm")

    # Xác định các task cần chạy
    tasks = []
    moving_dir = base_dir / "Data/Moving"
    f_rect = moving_dir / "Rectangle_315G2_8294x3609.csv"
    f_square = moving_dir / "Square_315G2_2400x3618mm.csv"
    f_straight = moving_dir / "315G2_forward_6163mm.csv"

    if args.data is not None:
        dpath = Path(args.data)
        if not dpath.is_absolute():
            dpath = base_dir / dpath
        dname = dpath.name.lower()
        if "rect" in dname or "8294" in dname:
            m = "rectangle"
        elif "square" in dname or "2400" in dname:
            m = "square"
        else:
            m = "straight"
        tasks.append((dpath, m, base_out_dir))
    elif args.mode == "all":
        if f_straight.exists():
            tasks.append((f_straight, "straight", base_out_dir / "Straight"))
        if f_square.exists():
            tasks.append((f_square, "square", base_out_dir / "Square_2400x3618"))
        if f_rect.exists():
            tasks.append((f_rect, "rectangle", base_out_dir / "Rectangle_8294x3609"))
    elif args.mode in ("rectangle", "rect"):
        if f_rect.exists():
            tasks.append((f_rect, "rectangle", base_out_dir))
    elif args.mode == "square":
        if f_square.exists():
            tasks.append((f_square, "square", base_out_dir))
    elif args.mode == "straight":
        if f_straight.exists():
            tasks.append((f_straight, "straight", base_out_dir))
    else:  # auto: ưu tiên file Rectangle mới nhất nếu có
        if f_rect.exists():
            tasks.append((f_rect, "rectangle", base_out_dir))
        elif f_square.exists():
            tasks.append((f_square, "square", base_out_dir))
        elif f_straight.exists():
            tasks.append((f_straight, "straight", base_out_dir))

    for data_path, mode, out_dir in tasks:
        out_dir.mkdir(parents=True, exist_ok=True)
        print("\n" + "-" * 76)
        print(f"[*] ĐANG XỬ LÝ KỊCH BẢN: {mode.upper()} ({data_path.name})")
        print(f"[*] Thư mục lưu kết quả: {out_dir}")
        print("-" * 76)

        # 1. Đọc dữ liệu và chiếu Pythagoras
        cycles, anchor_keys = load_and_project_data(data_path, anchors, anchor_height=args.anchor_height)

        # 2. LSE
        print("[*] Đang thực thi định vị LSE (Multilateration)...")
        lse_pos = run_lse(cycles, anchor_keys, anchors)

        # 3. KF
        print("[*] Đang thực thi bộ lọc tuyến tính KF...")
        kf_pos, kf_vel = run_kf(cycles, lse_pos, sigma_a=args.sigma_a, sigma_meas=args.sigma_meas)

        # 4. EKF
        print("[*] Đang thực thi bộ lọc mở rộng EKF...")
        ekf_pos, ekf_vel = run_ekf(cycles, anchor_keys, anchors, lse_pos, sigma_a=args.sigma_a, sigma_range=args.sigma_range)

        # 5. Đánh giá sai số
        rect_corners = None
        if mode == "straight":
            metrics_df, eval_idx, gt_trajectory = evaluate_straight(
                cycles, lse_pos, kf_pos, ekf_pos, straight_info
            )
        elif mode == "rectangle":
            metrics_df, eval_idx, gt_trajectory, rect_corners = evaluate_rectangle(
                cycles, lse_pos, kf_pos, ekf_pos, rectangle_info
            )
        else:  # square
            metrics_df, eval_idx, gt_trajectory, rect_corners = evaluate_rectangle(
                cycles, lse_pos, kf_pos, ekf_pos, square_info
            )

        # Lưu CSV summary
        metrics_csv_path = out_dir / "metrics_summary.csv"
        metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8")
        print(f"[+] Đã lưu bảng tổng hợp chỉ số sai số: {metrics_csv_path}")

        # Lưu CSV chi tiết
        detail_records = []
        for i, c_idx in enumerate(eval_idx):
            c = cycles[c_idx]
            p_lse = lse_pos[c_idx]
            p_kf = kf_pos[c_idx]
            p_ekf = ekf_pos[c_idx]
            p_gt = gt_trajectory[i]

            detail_records.append({
                "timestamp": c["timestamp"],
                "cycle_idx": c_idx,
                "robot_V": c["robot_V"],
                "robot_deg": c["robot_deg"],
                "LSE_x": p_lse[0], "LSE_y": p_lse[1],
                "KF_x": p_kf[0], "KF_y": p_kf[1],
                "EKF_x": p_ekf[0], "EKF_y": p_ekf[1],
                "GT_x": p_gt[0], "GT_y": p_gt[1],
                "Error_LSE_2D_mm": np.linalg.norm(p_lse - p_gt),
                "Error_KF_2D_mm": np.linalg.norm(p_kf - p_gt),
                "Error_EKF_2D_mm": np.linalg.norm(p_ekf - p_gt),
            })
        detail_df = pd.DataFrame(detail_records)
        detail_csv_path = out_dir / "trajectory_estimates.csv"
        detail_df.to_csv(detail_csv_path, index=False, encoding="utf-8")
        print(f"[+] Đã lưu dữ liệu chi tiết quỹ đạo: {detail_csv_path}")

        # 6. Đồ thị
        print("[*] Đang kết xuất 5 đồ thị trực quan hóa...")
        plot_results(out_dir, anchors, cycles, eval_idx,
                     lse_pos, kf_pos, ekf_pos, gt_trajectory,
                     mode=mode, rect_corners=rect_corners)

        # 7. In bảng kết quả
        print("\n" + "=" * 76)
        print(f"            KẾT QUẢ ĐÁNH GIÁ MAE & RMSE ({mode.upper()})")
        print("=" * 76)
        print(f"{'Method':<6} | {'Chỉ số đánh giá (Metric)':<38} | {'MAE (mm)':<9} | {'RMSE (mm)':<9} | {'MAE (cm)':<8} | {'RMSE (cm)':<8}")
        print("-" * 92)
        for _, row in metrics_df.iterrows():
            print(f"{row['Method']:<6} | {row['Metric']:<38} | {row['MAE_mm']:>8.2f}  | {row['RMSE_mm']:>8.2f}  | {row['MAE_cm']:>7.2f}  | {row['RMSE_cm']:>7.2f}")
        print("=" * 76)


if __name__ == "__main__":
    main()
