#!/usr/bin/env python3
"""
run_all_ablation.py
===================
Công cụ chạy toàn diện Ablation Study (Thực nghiệm bóc tách đóng góp các thành phần)
chỉ trong 1 lần chạy duy nhất từ file CSV thực nghiệm:

Thực hiện 2 bài toán Ablation chuẩn quốc tế:
1. Ablation Thành phần Thuật toán (Component Ablation):
   - Mức 1: Baseline LSE Thô (Thuần UWB, Không CNN, Không EKF/FGO)
   - Mức 2: SF-EKF Thô (UWB + Odometry/IMU, Không CNN)
   - Mức 3: CNN-LSE (Chỉ bù CNN, Không EKF, Không FGO)
   - Mức 4: CNN-EKF (CNN + SF-EKF)
   - Mức 5: FGO-EKF (KLTN Đề xuất: CNN + EKF Prior + Gauss-Newton FGO W=4)

2. Ablation Cửa sổ trượt FGO (Sliding Window Size Ablation):
   - Khảo sát W = 1, 2, 3, 4, 5, 6, 8, 10, 12, 16
   - Bóc tách thời gian tính toán (Latency / Inference Time) và độ bão hòa sai số

Tự động xuất bảng tổng hợp ra terminal và lưu file CSV kết quả để đưa thẳng vào KLTN.
"""

import os, sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uwb_common, realtime_fgoekf, realtime_ekf, realtime_cnnekf, realtime_cnnfgo

def dist_to_segment(p, a, b):
    ab = b - a
    ab_sq = np.dot(ab, ab)
    if ab_sq < 1e-9: return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))

def calc_errors_rect(pts, P1, P2, P3, P4):
    errs = []
    for p in pts:
        d1 = dist_to_segment(p, P1, P2)
        d2 = dist_to_segment(p, P2, P3)
        d3 = dist_to_segment(p, P3, P4)
        d4 = dist_to_segment(p, P4, P1)
        errs.append(min(d1, d2, d3, d4))
    return np.array(errs, dtype=np.float64)

def compute_stats(errs, name, latency_ms=None):
    return {
        "Phương pháp / Cấu hình": name,
        "RMSE (mm)": float(np.sqrt(np.mean(errs**2))),
        "MAE (mm)": float(np.mean(errs)),
        "Median P50 (mm)": float(np.median(errs)),
        "P90 (mm)": float(np.percentile(errs, 90)),
        "P95 (mm)": float(np.percentile(errs, 95)),
        "Max (mm)": float(np.max(errs)),
        "STD (mm)": float(np.std(errs)),
        "Thời gian/chu kỳ (ms)": float(latency_ms) if latency_ms is not None else 0.0
    }

def main():
    parser = argparse.ArgumentParser(description="Chạy toàn bộ Ablation Study trong 1 lần từ file CSV.")
    parser.add_argument("-i", "--input", required=True, help="Đường dẫn file CSV dữ liệu (vd: HCN_8590x3170.csv)")
    parser.add_argument("-o", "--output-dir", default=".", help="Thư mục lưu kết quả CSV")
    parser.add_argument("--x0", type=float, default=301.0, help="Tọa độ X điểm xuất phát (mm)")
    parser.add_argument("--y0", type=float, default=789.0, help="Tọa độ Y điểm xuất phát (mm)")
    parser.add_argument("--len-x", type=float, default=8590.0, help="Chiều dài cạnh X hình chữ nhật (mm)")
    parser.add_argument("--len-y", type=float, default=3170.0, help="Chiều dài cạnh Y hình chữ nhật (mm)")
    args = parser.parse_args()

    csv_path = Path(args.input)
    if not csv_path.exists():
        print(f"❌ Không tìm thấy file: {csv_path}")
        sys.exit(1)

    print("=" * 80)
    print("       🔬 CHƯƠNG TRÌNH CHẠY TOÀN BỘ ABLATION STUDY ĐỊNH VỊ UWB (KLTN)")
    print(f"       📂 Tệp dữ liệu đầu vào: {csv_path.name}")
    print(f"       📐 Hình chữ nhật quy chuẩn: {args.len_x:.0f} x {args.len_y:.0f} mm, Bắt đầu: ({args.x0:.0f}, {args.y0:.0f})")
    print("=" * 80)

    df = pd.read_csv(csv_path)
    print(f"[*] Đã nạp {len(df):,} bản ghi từ CSV.")

    # Các đỉnh hình chữ nhật
    x0, y0, L, W = args.x0, args.y0, args.len_x, args.len_y
    P1 = np.array([x0, y0])
    P2 = np.array([x0 + L, y0])
    P3 = np.array([x0 + L, y0 + W])
    P4 = np.array([x0, y0 + W])

    anchors = {
        "0x1001": np.array([0.0, 0.0]),
        "0x1002": np.array([0.0, 5909.0]),
        "0x1003": np.array([10236.0, 5909.0]),
        "0x1004": np.array([10236.0, 0.0])
    }
    anchor_keys = sorted(list(anchors.keys()))

    # Gom các chu kỳ 4 anchor
    print("[*] Đang tiền xử lý các chu kỳ đo...")
    cycles = []
    curr_3d = {}
    curr_2d_raw = {}
    curr_bias = {}
    curr_plos = {}
    last_v = 0.0
    last_deg = 0.0

    for idx, row in df.iterrows():
        aid = str(row["anchor_id"]).lower()
        r3d = float(row["range_raw_3d"])
        r2d = float(row.get("range_proj_2d", np.sqrt(max(10.0, r3d**2 - 1200.0**2))))
        b_hat = float(row.get("bias_hat", 0.0))
        p_l = float(row.get("p_los", 0.8))

        curr_3d[aid] = r3d
        curr_2d_raw[aid] = r2d
        curr_bias[aid] = b_hat
        curr_plos[aid] = p_l

        if pd.notnull(row.get("robot_v")): last_v = float(row["robot_v"])
        if pd.notnull(row.get("robot_deg")): last_deg = float(row["robot_deg"])

        if len(curr_3d) >= 4:
            cycles.append({
                "t": float(row["timestamp"]),
                "v": last_v,
                "deg": last_deg,
                "ranges_3d": curr_3d.copy(),
                "ranges_2d_raw": curr_2d_raw.copy(),
                "biases": curr_bias.copy(),
                "plos": curr_plos.copy()
            })
            curr_3d.clear()
            curr_2d_raw.clear()
            curr_bias.clear()
            curr_plos.clear()

    N_c = len(cycles)
    print(f"[+] Đã trích xuất thành công {N_c:,} chu kỳ 4-Anchor hoàn chỉnh.")

    # ─────────────────────────────────────────────────────────────────────────
    # PHẦN 1: COMPONENT ABLATION (BÓC TÁCH ĐÓNG GÓP TỪNG THÀNH PHẦN THUẬT TOÁN)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  📊 PHẦN 1: BÓC TÁCH ĐÓNG GÓP THÀNH PHẦN THUẬT TOÁN (COMPONENT ABLATION)")
    print("=" * 80)

    comp_results = []

    # 1.1 Baseline LSE Thô
    print("  [1/5] Đang giải Baseline LSE Thô (Thuần UWB 4-Anchor, Không AI/EKF/FGO)...")
    t0 = time.time()
    lse_raw_poses = []
    for c in cycles:
        pos = uwb_common.solve_lse_full(anchor_keys, anchors, c["ranges_2d_raw"])
        lse_raw_poses.append(pos)
    lat_1 = (time.time() - t0) / N_c * 1000.0
    errs_1 = calc_errors_rect(lse_raw_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_1, "1. Baseline LSE Thô (Raw UWB, No AI/EKF/FGO)", lat_1))

    # 1.2 Baseline SF-EKF Thô (Không CNN)
    print("  [2/5] Đang giải Baseline SF-EKF Thô (UWB Thô + Odom/IMU, Không CNN)...")
    t0 = time.time()
    ekf_tracker = realtime_ekf.RealtimeBaselineEKFTracker(anchors, 1200.0)
    ekf_poses = []
    for c in cycles:
        pos, _, _ = ekf_tracker.process_cycle(c["t"], c["v"], c["deg"], c["ranges_3d"])
        ekf_poses.append(pos)
    lat_2 = (time.time() - t0) / N_c * 1000.0
    errs_2 = calc_errors_rect(ekf_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_2, "2. SF-EKF Thô (UWB + Odom/IMU, No CNN)", lat_2))

    # 1.3 CNN-LSE (Chỉ bù CNN, Không EKF/FGO)
    print("  [3/5] Đang giải CNN-LSE (Chỉ bù Bias CNN, Không EKF, Không FGO)...")
    t0 = time.time()
    cnn_lse_poses = []
    for c in cycles:
        corr_2d = {aid: max(10.0, c["ranges_2d_raw"][aid] - c["biases"].get(aid, 0.0)) for aid in anchor_keys}
        pos = uwb_common.solve_lse_full(anchor_keys, anchors, corr_2d)
        cnn_lse_poses.append(pos)
    lat_3 = (time.time() - t0) / N_c * 1000.0
    errs_3 = calc_errors_rect(cnn_lse_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_3, "3. CNN-LSE (Chỉ bù CNN, No EKF/FGO)", lat_3))

    # 1.4 CNN-EKF
    print("  [4/5] Đang giải CNN-EKF (Tiny 1D-CNN + SF-EKF)...")
    t0 = time.time()
    cnnekf_tracker = realtime_cnnekf.RealtimeCNNEKFTracker(anchors, 1200.0)
    cnnekf_poses = []
    for c in cycles:
        pos, _, _ = cnnekf_tracker.process_cycle(c["t"], c["v"], c["deg"], c["ranges_3d"], c["biases"], c["plos"])
        cnnekf_poses.append(pos)
    lat_4 = (time.time() - t0) / N_c * 1000.0
    errs_4 = calc_errors_rect(cnnekf_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_4, "4. CNN-EKF (CNN + SF-EKF)", lat_4))

    # 1.5 CNN-FGO (Pure-FGO không EKF)
    print("  [5/6] Đang giải CNN-FGO (Pure-FGO không EKF: CNN + Odometry + FGO W=4)...")
    t0 = time.time()
    cnnfgo_tracker = realtime_cnnfgo.RealtimePureFGOTracker(anchors, 1200.0, window_size=4)
    cnnfgo_poses = []
    for c in cycles:
        pos, _, _ = cnnfgo_tracker.process_cycle(c["t"], c["v"], c["deg"], c["ranges_3d"], c["biases"], c["plos"])
        cnnfgo_poses.append(pos)
    lat_pure = (time.time() - t0) / N_c * 1000.0
    errs_pure = calc_errors_rect(cnnfgo_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_pure, "5. CNN-FGO (Pure-FGO không EKF W=4)", lat_pure))

    # 1.6 FGO-EKF (Đề xuất W=4)
    print("  [6/6] Đang giải FGO-EKF Đề xuất (CNN + EKF Prior + Gauss-Newton FGO W=4)...")
    t0 = time.time()
    fgo_tracker = realtime_fgoekf.RealtimeFGOEKFTracker(anchors, 1200.0, window_size=4)
    fgo_poses = []
    for c in cycles:
        pos, _, _ = fgo_tracker.process_cycle(c["t"], c["v"], c["deg"], c["ranges_3d"], c["biases"], c["plos"])
        fgo_poses.append(pos)
    lat_5 = (time.time() - t0) / N_c * 1000.0
    errs_5 = calc_errors_rect(fgo_poses, P1, P2, P3, P4)
    comp_results.append(compute_stats(errs_5, "6. FGO-EKF (KLTN Đề xuất: CNN + EKF + FGO W=4)", lat_5))

    df_comp = pd.DataFrame(comp_results)
    print("\n" + df_comp.to_string(index=False))

    # ─────────────────────────────────────────────────────────────────────────
    # PHẦN 2: SLIDING WINDOW SIZE ABLATION (KHẢO SÁT KÍCH THƯỚC CỬA SỔ W)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  🔍 PHẦN 2: KHẢO SÁT KÍCH THƯỚC CỬA SỔ TRƯỢT FGO (WINDOW SIZE ABLATION)")
    print("=" * 80)

    window_list = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
    win_results = []

    for w in window_list:
        t0 = time.time()
        w_tracker = realtime_fgoekf.RealtimeFGOEKFTracker(anchors, 1200.0, window_size=w)
        w_poses = []
        for c in cycles:
            pos, _, _ = w_tracker.process_cycle(c["t"], c["v"], c["deg"], c["ranges_3d"], c["biases"], c["plos"])
            w_poses.append(pos)
        lat_w = (time.time() - t0) / N_c * 1000.0
        errs_w = calc_errors_rect(w_poses, P1, P2, P3, P4)
        stat = compute_stats(errs_w, f"Cửa sổ W = {w}", lat_w)
        stat["Window Size W"] = w
        win_results.append(stat)
        print(f"  • W = {w:2d}: RMSE = {stat['RMSE (mm)']:6.2f} mm | Median = {stat['Median P50 (mm)']:6.2f} mm | Max = {stat['Max (mm)']:6.2f} mm | Độ trễ = {lat_w:5.2f} ms")

    df_win = pd.DataFrame(win_results)[[
        "Window Size W", "RMSE (mm)", "MAE (mm)", "Median P50 (mm)", "P90 (mm)", "P95 (mm)", "Max (mm)", "Thời gian/chu kỳ (ms)"
    ]]
    print("\n" + df_win.to_string(index=False))

    # Lưu kết quả ra file CSV
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_comp_path = out_dir / "ablation_components_summary.csv"
    out_win_path = out_dir / "ablation_window_size_summary.csv"

    df_comp.to_csv(out_comp_path, index=False, encoding="utf-8-sig")
    df_win.to_csv(out_win_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("🎉 ĐÃ HOÀN THÀNH TOÀN BỘ ABLATION STUDY!")
    print(f"📁 File 1 (Bóc tách thành phần) : {out_comp_path.resolve()}")
    print(f"📁 File 2 (Khảo sát cửa sổ W)  : {out_win_path.resolve()}")
    print("=" * 80)

if __name__ == "__main__":
    main()
