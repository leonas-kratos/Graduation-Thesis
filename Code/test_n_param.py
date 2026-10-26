#!/usr/bin/env python3
"""
test_n_param.py
Khảo sát toàn diện ảnh hưởng của tham số n từ 1 đến 20 đối với FGO-EKF mới cập nhật:
  1. Thử nghiệm A: Thay đổi số vòng lặp Gauss-Newton n_iter từ 1 đến 20 (cửa sổ cố định W=10)
  2. Thử nghiệm B: Thay đổi kích thước cửa sổ trượt window_size (W) từ 1 đến 20 (n_iter cố định = 3)
Đánh giá trên quỹ đạo vật cản khó nhất: Board_Rectangle (dual-anchor blockage).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipeline import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_loop_ground_truth, dist_to_rect
)
from fgo_ekf import run_fgoekf_tracking

def main():
    print("=" * 80)
    print("KHẢO SÁT ẢNH HƯỞNG CỦA THAM SỐ n TỪ 1 ĐẾN 20 TRÊN FGO-EKF (V2)")
    print("=" * 80)

    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(
        get_path("Data/Setup/Setup_A0_A1_A2_A3.txt"), return_board=True
    )
    anchor_keys = sorted(anchors.keys())
    board_info["closed"] = True

    model = tf.keras.models.load_model("Code/models/fgo_ekf_tiny_cnn.keras")
    split_data = np.load("Data/splits/split_random_14sessions_phy7.npz")
    scaler = StandardScaler()
    scaler.fit(split_data["X_tr"])

    cycles_board, _ = load_cycles_with_features(
        get_path("Data/Moving/Moving_Rectangle_Board_3and4.csv"), anchors
    )
    gt_all, loop_idx = build_loop_ground_truth(cycles_board, board_info)
    gt_loop = gt_all[loop_idx]
    init_pos = board_info["p1"]
    P1c, P2c, P3c, P4c, P5c = board_info["p1"], board_info["p2"], board_info["p3"], board_info["p4"], board_info.get("p5")

    # =========================================================================
    # THỬ NGHIỆM A: n = n_iter (Số vòng lặp Gauss-Newton từ 1 đến 20, W=10)
    # =========================================================================
    print("\n--- THỬ NGHIỆM A: THAY ĐỔI SỐ VÒNG LẶP GAUSS-NEWTON n_iter TỪ 1 ĐẾN 20 (W=10) ---")
    print(f"{'n_iter':<8} {'P2P MAE (mm)':<14} {'P2P RMSE (mm)':<15} {'CTR MAE (mm)':<14} {'CTR RMSE (mm)':<15} {'Time (s)':<10}")
    print("-" * 80)

    res_n_iter = []
    for n_it in range(1, 21):
        t0 = time.time()
        pos = run_fgoekf_tracking(
            cycles_board, anchor_keys, anchors, init_pos,
            model=model, scaler=scaler,
            window_size=10, n_gn_iter=n_it, use_gdop=True
        )[loop_idx]
        t_el = time.time() - t0
        e_p2p = np.linalg.norm(pos - gt_loop, axis=1)
        e_ctr = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c, P5c) for p in pos])
        
        mae_p2p = np.mean(e_p2p)
        rmse_p2p = np.sqrt(np.mean(e_p2p**2))
        mae_ctr = np.mean(e_ctr)
        rmse_ctr = np.sqrt(np.mean(e_ctr**2))

        print(f"{n_it:<8} {mae_p2p:<14.2f} {rmse_p2p:<15.2f} {mae_ctr:<14.2f} {rmse_ctr:<15.2f} {t_el:<10.3f}")
        res_n_iter.append({
            "n": n_it, "Param": "n_iter", "P2P_MAE_mm": mae_p2p, "P2P_RMSE_mm": rmse_p2p,
            "Contour_MAE_mm": mae_ctr, "Contour_RMSE_mm": rmse_ctr, "Time_s": t_el
        })

    # =========================================================================
    # THỬ NGHIỆM B: n = window_size (Kích thước cửa sổ W từ 1 đến 20, n_iter=3)
    # =========================================================================
    print("\n--- THỬ NGHIỆM B: THAY ĐỔI KÍCH THƯỚC CỬA SỔ TRƯỢT W (window_size) TỪ 1 ĐẾN 20 (n_iter=3) ---")
    print(f"{'W (window)':<12} {'P2P MAE (mm)':<14} {'P2P RMSE (mm)':<15} {'CTR MAE (mm)':<14} {'CTR RMSE (mm)':<15} {'Time (s)':<10}")
    print("-" * 80)

    res_window = []
    for w in range(1, 21):
        t0 = time.time()
        pos = run_fgoekf_tracking(
            cycles_board, anchor_keys, anchors, init_pos,
            model=model, scaler=scaler,
            window_size=w, n_gn_iter=3, use_gdop=True
        )[loop_idx]
        t_el = time.time() - t0
        e_p2p = np.linalg.norm(pos - gt_loop, axis=1)
        e_ctr = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c, P5c) for p in pos])
        
        mae_p2p = np.mean(e_p2p)
        rmse_p2p = np.sqrt(np.mean(e_p2p**2))
        mae_ctr = np.mean(e_ctr)
        rmse_ctr = np.sqrt(np.mean(e_ctr**2))

        print(f"{w:<12} {mae_p2p:<14.2f} {rmse_p2p:<15.2f} {mae_ctr:<14.2f} {rmse_ctr:<15.2f} {t_el:<10.3f}")
        res_window.append({
            "n": w, "Param": "window_size", "P2P_MAE_mm": mae_p2p, "P2P_RMSE_mm": rmse_p2p,
            "Contour_MAE_mm": mae_ctr, "Contour_RMSE_mm": rmse_ctr, "Time_s": t_el
        })

    # Lưu kết quả tổng hợp
    df_all = pd.concat([pd.DataFrame(res_n_iter), pd.DataFrame(res_window)], ignore_index=True)
    out_csv = Path("result/Moving/fgo_ekf_n_sensitivity_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_csv, index=False)
    print(f"\n[HOÀN TẤT] Toàn bộ kết quả đã được lưu tại: {out_csv}")

if __name__ == "__main__":
    main()
