#!/usr/bin/env python3
"""
run_realtime_visualizer.py
==========================
Giao diện trực quan hóa thời gian thực (Real-time Live 2D Visualizer GUI):
  - Hiển thị bản đồ 2D phòng thí nghiệm với 4 Anchor cố định.
  - Vẽ vết di chuyển thời gian thực (Realtime Trajectory Trail) của xe Robot.
  - Vẽ đường Ground Truth đối sánh.
  - Bảng đồng hồ HUD trực tiếp: Tọa độ (X, Y) hiện tại, Vận tốc v, Góc lái θ, GDOP và Latency (ms).
  - Hỗ trợ lưu video/GIF hoặc hiển thị cửa sổ Matplotlib trực tiếp.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "realtime_replay"))
from engine import TinyCNNNumpyEngine, RealtimeFGOEKFTracker
from replay_streamer import ReplayStreamer, parse_anchor_setup


def main():
    parser = argparse.ArgumentParser(description="Giao diện trực quan hóa định vị thời gian thực FGO-EKF.")
    parser.add_argument("--csv", type=str, default=str(ROOT / "Data/Moving/Moving_Rectangle_Board_3and4.csv"),
                        help="Đường dẫn file CSV thực nghiệm")
    parser.add_argument("--setup", type=str, default=str(ROOT / "realtime_replay/setup.txt"),
                        help="Đường dẫn file setup.txt")
    parser.add_argument("--model-npz", type=str, default=str(ROOT / "realtime_replay/models/fgo_ekf_weights_numpy.npz"),
                        help="File trọng số AI (.npz)")
    parser.add_argument("--fps", type=float, default=20.0,
                        help="Tần số cập nhật hiển thị (Hz, mặc định: 20)")
    parser.add_argument("--speed", type=float, default=2.0,
                        help="Hệ số tua nhanh hiển thị (mặc định: 2.0x)")
    parser.add_argument("--save-anim", type=str, default=None,
                        help="Tên file ảnh/video để lưu (ví dụ: visualizer_demo.png)")
    parser.add_argument("--window", type=int, default=10,
                        help="Kích thước cửa sổ trượt FGO (mặc định: W=10)")
    parser.add_argument("--headless", action="store_true",
                        help="Chạy không cần màn hình đồ họa (dành cho server/SSH)")
    args = parser.parse_args()

    if args.headless or args.save_anim:
        matplotlib.use("Agg")

    anchors = parse_anchor_setup(args.setup)
    ai_engine = TinyCNNNumpyEngine(args.model_npz)
    tracker = RealtimeFGOEKFTracker(anchors, window_size=args.window)
    streamer = ReplayStreamer(args.csv, fps=args.fps, speed_factor=args.speed)

    # Khởi tạo cửa sổ đồ họa
    plt.ion() if not (args.headless or args.save_anim) else None
    fig, ax = plt.subplots(figsize=(12, 8), dpi=120)

    # Tọa độ phòng chuẩn (mm -> m)
    ax.set_xlim(-1.0, 11.5)
    ax.set_ylim(-1.0, 7.5)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlabel("X (m)", fontsize=11, weight="bold")
    ax.set_ylabel("Y (m)", fontsize=11, weight="bold")
    ax.set_title("PROPOSED FGO-EKF REAL-TIME LOCALIZATION REPLAY", fontsize=13, weight="bold")

    # Vẽ các Anchor
    colors_anc = {"0x1001": "#e74c3c", "0x1002": "#3498db", "0x1003": "#e67e22", "0x1004": "#9b59b6"}
    for aid, pos in anchors.items():
        x_m, y_m = pos[0] * 0.001, pos[1] * 0.001
        c = colors_anc.get(aid, "black")
        ax.plot(x_m, y_m, marker="^", markersize=12, color=c, markeredgecolor="black")
        ax.text(x_m, y_m + 0.25, f"{aid.upper()}\n({x_m:.1f}, {y_m:.1f})",
                ha="center", fontsize=8.5, weight="bold", color=c)

    # Vẽ đường Ground Truth tham chiếu (nếu nhận diện được kịch bản)
    csv_lower = Path(args.csv).name.lower()
    gt_pts = None
    if "board" in csv_lower:
        gt_pts = np.array([[301, 789], [6331, 789], [6191, 4229], [211, 4099], [431, 849], [301, 789]]) * 0.001
    elif "rectangle" in csv_lower:
        gt_pts = np.array([[301, 789], [301 + 8294, 789], [301 + 8294, 789 + 3609], [301, 789 + 3609], [301, 789]]) * 0.001
    elif "square" in csv_lower:
        gt_pts = np.array([[6163, 789], [6163 + 2400, 789], [6163 + 2400, 789 + 3618], [6163, 789 + 3618], [6163, 789]]) * 0.001

    if gt_pts is not None:
        ax.plot(gt_pts[:, 0], gt_pts[:, 1], "k--", lw=1.8, label="Reference Path (GT)", alpha=0.65, zorder=2)
        # Đánh dấu tất cả các điểm mốc P1..P5
        n_unique_pts = len(gt_pts) - 1 if np.allclose(gt_pts[0], gt_pts[-1]) else len(gt_pts)
        for p_idx in range(n_unique_pts):
            p = gt_pts[p_idx]
            pname = f"P{p_idx + 1}"
            pcolor = "#d35400" if pname in ["P1", "P5"] else "black"
            ax.plot(p[0], p[1], "o", color=pcolor, markersize=7, markeredgecolor="white", mew=1.0, zorder=4)
            dx = 0.28 if p_idx in [1, 2] else -0.32
            dy = -0.32 if p_idx in [0, 1, 4] else 0.25
            if pname == "P5":
                dx, dy = 0.32, 0.22
            ax.text(p[0] + dx, p[1] + dy, pname, fontsize=9, weight="bold", color=pcolor, zorder=5,
                    bbox=dict(boxstyle="circle,pad=0.15", facecolor="white", edgecolor=pcolor, alpha=0.9))

    # Các đối tượng vẽ động
    line_trail, = ax.plot([], [], "g-", lw=2.2, label="FGO-EKF Realtime Trajectory", alpha=0.85, zorder=5)
    robot_dot, = ax.plot([], [], "o", color="#27ae60", markersize=10, markeredgecolor="black", zorder=10)
    ray_lines = [ax.plot([], [], ":", lw=1.0, alpha=0.5)[0] for _ in anchors]

    # HUD Box
    hud_text = ax.text(0.02, 0.96, "", transform=ax.transAxes, verticalalignment="top",
                       fontsize=9.5, fontfamily="monospace",
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#27ae60", alpha=0.9))
    ax.legend(loc="lower right", fontsize=9.5)

    trail_x, trail_y = [], []
    print("\n[*] Đang khởi chạy Realtime Visualizer ...")

    step_cnt = 0
    for cycle in streamer.stream():
        step_cnt += 1
        v = cycle["robot_v"]
        deg = cycle["robot_deg"]
        ranges = cycle["ranges_2d"]
        features = cycle["features"]

        # 1. AI inference
        t0 = time.perf_counter()
        cnn_biases = {aid: ai_engine.predict_bias(f) for aid, f in features.items()}
        # 2. Tracking
        pos_est, t_track, info = tracker.step(ranges, v, deg, cnn_biases)
        t_lat = (time.perf_counter() - t0) * 1000.0

        x_m, y_m = pos_est[0] * 0.001, pos_est[1] * 0.001
        trail_x.append(x_m)
        trail_y.append(y_m)

        # Cập nhật GUI mỗi 2 chu kỳ để tối ưu fps hiển thị
        if step_cnt % 2 == 0 or step_cnt == 1:
            line_trail.set_data(trail_x, trail_y)
            robot_dot.set_data([x_m], [y_m])

            # Vẽ tia nối tới các Anchor
            for idx, (aid, pa) in enumerate(anchors.items()):
                if aid in ranges:
                    ray_lines[idx].set_data([x_m, pa[0] * 0.001], [y_m, pa[1] * 0.001])
                    ray_lines[idx].set_color(colors_anc.get(aid, "gray"))

            hud_str = (
                f"Cycle   : {cycle['cycle_idx']}/{cycle['total_cycles']}\n"
                f"Position: X = {x_m:.2f} m, Y = {y_m:.2f} m\n"
                f"Velocity: {v:.1f} cm/s | Heading: {deg:.0f}°\n"
                f"GDOP    : {info['gdop']:.2f}\n"
                f"Latency : {t_lat:.2f} ms ({1000.0/max(0.1, t_lat):.0f} Hz max)"
            )
            hud_text.set_text(hud_str)

            if not (args.headless or args.save_anim):
                if not plt.fignum_exists(fig.number):
                    print("\n[*] Cửa sổ trực quan hóa đã được người dùng đóng.")
                    break
                try:
                    plt.pause(0.001)
                except Exception:
                    break

    if args.save_anim:
        fig.savefig(args.save_anim, bbox_inches="tight")
        print(f"[+] Đã lưu ảnh tổng kết visualizer vào: {args.save_anim}")
    elif not args.headless:
        if plt.fignum_exists(fig.number):
            plt.ioff()
            print("\n[*] Hoàn tất phát lại. Nhấn đóng cửa sổ đồ họa để kết thúc.")
            plt.show()


if __name__ == "__main__":
    main()
