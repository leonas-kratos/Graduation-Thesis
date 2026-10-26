#!/usr/bin/env python3
"""
run_realtime_replay.py
======================
Chương trình thực thi định vị thời gian thực FGO-EKF ở chế độ Replay:
  - Đọc luồng dữ liệu thực nghiệm theo chu kỳ 20 Hz (hoặc tùy chỉnh).
  - Tầng AI: Pure NumPy Tiny 1D-CNN dự đoán Range Bias b̂_i trực tuyến từng anchor.
  - Tầng Tracker: Online FGO-EKF cập nhật vị trí trực tuyến theo từng chu kỳ.
  - Đo đạc chính xác độ trễ tính toán (Execution Latency ms) của từng chu kỳ.
  - Hiển thị trực tiếp tọa độ (X, Y), vận tốc, góc lái, GDOP và latency trên console.
  - Xuất file CSV kết quả định vị và bảng tổng kết hiệu năng thời gian thực.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "realtime_replay"))
from engine import TinyCNNNumpyEngine, RealtimeFGOEKFTracker
from replay_streamer import ReplayStreamer, parse_anchor_setup


def main():
    parser = argparse.ArgumentParser(description="Chạy phiên bản Realtime Replay của thuật toán đề xuất FGO-EKF.")
    parser.add_argument("--csv", type=str, default=str(ROOT / "Data/Moving/Moving_Rectangle_Board_3and4.csv"),
                        help="Đường dẫn file CSV thực nghiệm di chuyển để replay")
    parser.add_argument("--setup", type=str, default=str(ROOT / "realtime_replay/setup.txt"),
                        help="Đường dẫn file tọa độ Anchor (setup.txt)")
    parser.add_argument("--model-npz", type=str, default=str(ROOT / "realtime_replay/models/fgo_ekf_weights_numpy.npz"),
                        help="File trọng số Pure NumPy Tiny 1D-CNN (.npz)")
    parser.add_argument("--fps", type=float, default=20.0,
                        help="Tần số phát lại thời gian thực (Hz, mặc định: 20.0 Hz, 0 = chạy hết tốc lực benchmark)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Hệ số tua nhanh thời gian (1.0 = thời gian thực, 2.0 = tua 2x)")
    parser.add_argument("--window", type=int, default=4,
                        help="Kích thước cửa sổ trượt FGO (mặc định: W=4 — chuẩn KLTN)")
    parser.add_argument("--max-cycles", type=int, default=None,
                        help="Giới hạn số chu kỳ chạy thử (mặc định: chạy hết file)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Đường dẫn file CSV xuất kết quả")
    args = parser.parse_args()

    print("=" * 80)
    print("      REAL-TIME REPLAY ENGINE: PROPOSED FGO-EKF INDOOR LOCALIZATION")
    print("=" * 80)
    print(f"[*] File dữ liệu replay : {Path(args.csv).name}")
    print(f"[*] Cấu hình Anchor     : {Path(args.setup).name}")
    print(f"[*] Mô hình AI Engine   : {Path(args.model_npz).name} (Pure NumPy, <10k params)")
    print(f"[*] Tần số Replay       : {'Tối đa (Benchmark)' if args.fps <= 0 else f'{args.fps * args.speed:.1f} Hz'}")
    print(f"[*] Cửa sổ trượt FGO (W): {args.window} bước")
    print("-" * 80)

    # 1. Khởi tạo Anchor Setup
    anchors = parse_anchor_setup(args.setup)
    print(f"[*] Đã nạp {len(anchors)} Anchor:")
    for aid, pos in sorted(anchors.items()):
        print(f"    - Anchor {aid:<8}: ({pos[0]:.1f}, {pos[1]:.1f}) mm")

    # 2. Khởi tạo AI Engine và Tracker
    ai_engine = TinyCNNNumpyEngine(args.model_npz)
    tracker = RealtimeFGOEKFTracker(anchors, window_size=args.window)

    # 3. Khởi tạo Streamer
    streamer = ReplayStreamer(args.csv, fps=args.fps, speed_factor=args.speed)

    # Thư mục lưu kết quả
    results_dir = ROOT / "realtime_replay/results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        t_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv_path = results_dir / f"replay_output_{Path(args.csv).stem}_{t_tag}.csv"
    else:
        out_csv_path = Path(args.output)

    # Bộ đệm ghi kết quả
    records = []
    latencies_ai = []
    latencies_tracker = []
    latencies_total = []

    print("\n" + "=" * 80)
    header_fmt = "{:<8} | {:<10} | {:<16} | {:<20} | {:<10} | {:<10}"
    print(header_fmt.format("Cycle", "Time (s)", "Odom (v, deg)", "Estimated (X, Y) cm", "GDOP", "Latency"))
    print("-" * 80)

    t_start_all = time.perf_counter()

    try:
        for cycle in streamer.stream():
            c_idx = cycle["cycle_idx"]
            v = cycle["robot_v"]
            deg = cycle["robot_deg"]
            ranges = cycle["ranges_2d"]
            features = cycle["features"]

            # --- A. BƯỚC SUY LUẬN AI THỜI GIAN THỰC CHO TỪNG ANCHOR ---
            t_ai_start = time.perf_counter()
            cnn_biases = {}
            for aid, feat_arr in features.items():
                b_pred = ai_engine.predict_bias(feat_arr)
                cnn_biases[aid] = b_pred
            t_ai = (time.perf_counter() - t_ai_start) * 1000.0

            # --- B. BƯỚC ĐỊNH VỊ FGO-EKF TRỰC TUYẾN ---
            pos_est, t_track, info = tracker.step(
                ranges_2d=ranges,
                robot_v=v,
                robot_deg=deg,
                cnn_biases=cnn_biases
            )

            t_total = t_ai + t_track

            latencies_ai.append(t_ai)
            latencies_tracker.append(t_track)
            latencies_total.append(t_total)

            # Đổi mm sang cm
            est_x_cm = pos_est[0] * 0.1
            est_y_cm = pos_est[1] * 0.1
            sim_time = (c_idx - 1) * 0.05

            records.append({
                "cycle": c_idx,
                "sim_time_sec": sim_time,
                "robot_v": v,
                "robot_deg": deg,
                "est_x_cm": est_x_cm,
                "est_y_cm": est_y_cm,
                "gdop": info["gdop"],
                "n_anchors": info["n_anchors"],
                "latency_ai_ms": t_ai,
                "latency_track_ms": t_track,
                "latency_total_ms": t_total,
            })

            # In định kỳ mỗi 5 chu kỳ hoặc chu kỳ cuối
            if c_idx % 5 == 0 or c_idx == 1:
                row_str = header_fmt.format(
                    f"{c_idx}/{cycle['total_cycles']}",
                    f"{sim_time:.2f}s",
                    f"{v:.1f} cm/s, {deg:.0f}°",
                    f"({est_x_cm:.1f}, {est_y_cm:.1f})",
                    f"{info['gdop']:.2f}",
                    f"{t_total:.2f} ms"
                )
                print(row_str)

            if args.max_cycles and c_idx >= args.max_cycles:
                print(f"\n[*] Đã đạt giới hạn {args.max_cycles} chu kỳ thử nghiệm.")
                break

    except KeyboardInterrupt:
        print("\n[!] Người dùng dừng quá trình replay (Ctrl+C).")

    t_wall_total = time.perf_counter() - t_start_all

    # 4. Lưu kết quả ra CSV
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv_path, index=False)
    print("-" * 80)
    print(f"[+] Đã lưu toàn bộ kết quả replay vào: {out_csv_path}")

    # 5. Thống kê hiệu năng Realtime
    n_processed = len(records)
    lat_arr = np.array(latencies_total)
    ai_arr = np.array(latencies_ai)
    tr_arr = np.array(latencies_tracker)

    print("\n" + "=" * 80)
    print("                 BÁO CÁO HIỆU NĂNG THỜI GIAN THỰC (REALTIME BENCHMARK)")
    print("=" * 80)
    print(f"  • Tổng số chu kỳ xử lý       : {n_processed:,} chu kỳ")
    print(f"  • Tổng thời gian thực thi   : {t_wall_total:.2f} s")
    print(f"  • Tốc độ thông lượng         : {n_processed / max(0.001, t_wall_total):.1f} chu kỳ/giây (Hz)")
    print("-" * 80)
    print("  • Độ trễ tính toán mỗi chu kỳ (Latency per Cycle):")
    print(f"    - AI Inference (4 Anchors) : Trung bình = {ai_arr.mean():.3f} ms | P95 = {np.percentile(ai_arr, 95):.3f} ms")
    print(f"    - FGO-EKF Tracker (W={args.window})    : Trung bình = {tr_arr.mean():.3f} ms | P95 = {np.percentile(tr_arr, 95):.3f} ms")
    print(f"    - Tổng độ trễ toàn chu kỳ  : Trung bình = {lat_arr.mean():.3f} ms | Median = {np.median(lat_arr):.3f} ms | Max = {lat_arr.max():.3f} ms")
    print("-" * 80)
    if lat_arr.mean() < 50.0:
        print(f"  [✓] ĐÁP ỨNG THỜI GIAN THỰC: Độ trễ {lat_arr.mean():.2f} ms << Ngưỡng chu kỳ 50 ms (20 Hz).")
        print(f"      Hệ thống chỉ tiêu tốn ~{(lat_arr.mean() / 50.0) * 100.0:.1f}% quỹ thời gian tính toán của CPU.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
