#!/usr/bin/env python3
"""
test_convergence_iterations.py
Thực nghiệm kiểm chứng tốc độ hội tụ và số vòng lặp: Pure-FGO vs FGO-EKF
Khảo sát số vòng lặp n_iter = 1, 2, 3, 4, 5, 6, 8, 10
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pipeline import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_straight_training_data, build_loop_ground_truth,
    train_fgo_ekf_model, dist_to_rect
)
from fgo_ekf import run_fgoekf_tracking
from pure_fgo import run_pure_fgo_tracking

def main():
    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(
        get_path("Data/Setup/Setup_A0_A1_A2_A3.txt"), return_board=True
    )
    anchor_keys = sorted(anchors.keys())
    board_info["closed"] = True

    print("1. Huấn luyện Tiny 1D-CNN...")
    cycles_straight, _ = load_cycles_with_features(
        get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(
        cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        split_data = np.load(split_path)
        scaler.fit(split_data["X_tr"])
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    else:
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    fgo_cnn_model = train_fgo_ekf_model(X_tr, y_tr_raw, scaler)

    print("\n2. Tải quỹ đạo Board_Rectangle (Kịch bản vật cản khó nhất)...")
    cycles_board, _ = load_cycles_with_features(
        get_path("Data/Moving/Moving_Rectangle_Board_3and4.csv"), anchors)
    gt_all, loop_idx = build_loop_ground_truth(cycles_board, board_info)
    gt_loop = gt_all[loop_idx]

    from run_fgoekf_evaluation import solve_lse_full
    init_pos = solve_lse_full(anchor_keys, anchors, cycles_board[loop_idx[0]]["ranges_2d"])

    P1c, P2c, P3c, P4c, P5c = board_info["p1"], board_info["p2"], board_info["p3"], board_info["p4"], board_info.get("p5")

    iters_to_test = [1, 2, 3, 4, 5, 6, 8, 10]
    results = []

    print("\n3. Bắt đầu thử nghiệm số vòng lặp n_iter...")
    print(f"{'Method':<12} {'n_iter':<8} {'Time (s)':<10} {'P2P MAE (mm)':<14} {'P2P RMSE (mm)':<15} {'CTR RMSE (mm)':<15}")
    print("-" * 75)

    for n_it in iters_to_test:
        # FGO-EKF (W=10)
        t0 = time.time()
        pos_fgo = run_fgoekf_tracking(
            cycles_board, anchor_keys, anchors, init_pos,
            model=fgo_cnn_model, scaler=scaler,
            window_size=10, n_gn_iter=n_it, use_gdop=True
        )[loop_idx]
        t_fgo = time.time() - t0
        e_p2p_fgo = np.linalg.norm(pos_fgo - gt_loop, axis=1)
        e_ctr_fgo = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c, P5c) for p in pos_fgo])
        mae_fgo = np.mean(e_p2p_fgo)
        rmse_fgo = np.sqrt(np.mean(e_p2p_fgo**2))
        ctr_rmse_fgo = np.sqrt(np.mean(e_ctr_fgo**2))

        print(f"{'FGO-EKF':<12} {n_it:<8} {t_fgo:<10.3f} {mae_fgo:<14.2f} {rmse_fgo:<15.2f} {ctr_rmse_fgo:<15.2f}")
        results.append({
            "Method": "FGO-EKF", "n_iter": n_it, "Time_s": t_fgo,
            "P2P_MAE": mae_fgo, "P2P_RMSE": rmse_fgo, "CTR_RMSE": ctr_rmse_fgo
        })

    print("-" * 75)
    for n_it in iters_to_test:
        # Pure-FGO (W=10)
        t0 = time.time()
        pos_pure = run_pure_fgo_tracking(
            cycles_board, anchor_keys, anchors, init_pos,
            model=fgo_cnn_model, scaler=scaler,
            window_size=10, n_gn_iter=n_it, use_gdop=True
        )[loop_idx]
        t_pure = time.time() - t0
        e_p2p_pure = np.linalg.norm(pos_pure - gt_loop, axis=1)
        e_ctr_pure = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c, P5c) for p in pos_pure])
        mae_pure = np.mean(e_p2p_pure)
        rmse_pure = np.sqrt(np.mean(e_p2p_pure**2))
        ctr_rmse_pure = np.sqrt(np.mean(e_ctr_pure**2))

        print(f"{'Pure-FGO':<12} {n_it:<8} {t_pure:<10.3f} {mae_pure:<14.2f} {rmse_pure:<15.2f} {ctr_rmse_pure:<15.2f}")
        results.append({
            "Method": "Pure-FGO", "n_iter": n_it, "Time_s": t_pure,
            "P2P_MAE": mae_pure, "P2P_RMSE": rmse_pure, "CTR_RMSE": ctr_rmse_pure
        })

    df = pd.DataFrame(results)
    out_csv = Path(__file__).resolve().parent.parent / "result" / "Moving" / "convergence_iterations_experiment.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nĐã lưu kết quả thực nghiệm chi tiết tại: {out_csv}")

if __name__ == "__main__":
    main()
