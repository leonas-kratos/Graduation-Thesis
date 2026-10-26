#!/usr/bin/env python3
"""
plot_paper2_error_histograms.py
===============================
Vẽ biểu đồ histogram phân phối sai số cự ly UWB theo đúng phong cách Fig. 10 của Paper 2
(Qiu Wang et al., IEEE Internet of Things Journal 2025):
  "Comparison of error histograms under different occlusion conditions:
   raw errors (red), predicted errors (blue), and corrected errors (orange)"

Bao gồm 6 điều kiện thực nghiệm (a) -> (f):
  (a) LOS Condition (Tầm nhìn thẳng trực tiếp, không che khuất)
  (b) Board NLOS (Vật cản bảng gỗ che khuất Anchors 3 & 4)
  (c) Table NLOS (Vật cản bàn thí nghiệm trong quỹ đạo Rectangle)
  (d) Multipath & Corner (Không gian phản xạ đa đường trong quỹ đạo Square)
  (e) Board_Rectangle Combined (Kịch bản che khuất thực tế nặng nhất)
  (f) Overall (Toàn bộ 26,220 mẫu cự ly kiểm thử)
"""

import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
from eval_pipeline import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_loop_ground_truth
)

OUT = ROOT / "result/Moving/Target_Papers_Style_Plots"
OUT.mkdir(parents=True, exist_ok=True)

MM2CM = 0.1  # Đổi từ mm sang cm cho trực quan


def extract_ranging_data():
    """Trích xuất toàn bộ dữ liệu đo cự ly thực tế, ground truth và bias dự đoán."""
    with open(ROOT / "models/scaler_57d.pkl", "rb") as f:
        scaler = pickle.load(f)
    import tensorflow as tf
    model = tf.keras.models.load_model(ROOT / "models/fgo_ekf_tiny_cnn.keras")

    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(setup_path, return_board=True)

    trajs = [
        ("Board_Rectangle", "Data/Moving/Moving_Rectangle_Board_3and4.csv", board_info),
        ("Rectangle", "Data/Moving/Rectangle_315G2_8294x3609.csv", rect_info),
        ("Square", "Data/Moving/Square_315G2_2400x3618mm.csv", square_info),
    ]

    all_feats = []
    all_raw = []
    all_meta = []  # (traj_name, anchor_id, is_board_nlos)

    for name, file_path, loop_info in trajs:
        cycles, anchor_keys = load_cycles_with_features(get_path(file_path), anchors)
        gt_all, loop_idx = build_loop_ground_truth(cycles, loop_info)
        gt = gt_all[loop_idx]
        for i, k in enumerate(loop_idx):
            pos_gt = gt[i]
            for aid in anchor_keys:
                pa = anchors[aid]
                dist_gt = np.linalg.norm(pos_gt - pa)
                r2d = cycles[k]["ranges_2d"].get(aid)
                feat = cycles[k]["features"].get(aid)
                if r2d is not None and feat is not None:
                    all_raw.append(r2d - dist_gt)
                    all_feats.append(feat)
                    is_board = (name == "Board_Rectangle" and aid in ["0x1003", "0x1004"])
                    all_meta.append((name, aid, is_board))

    X = np.array(all_feats, dtype=np.float32)
    raw_mm = np.array(all_raw, dtype=np.float32)
    X_scaled = scaler.transform(X)
    pred_bias_mm = model.predict(X_scaled, batch_size=512, verbose=0).flatten()
    corr_mm = raw_mm - pred_bias_mm

    # Chuyển đổi sang cm
    raw_cm = raw_mm * MM2CM
    pred_cm = pred_bias_mm * MM2CM
    corr_cm = corr_mm * MM2CM

    # Phân nhóm theo các điều kiện vật cản
    meta_arr = np.array(all_meta, dtype=object)
    mask_los = (meta_arr[:, 0] == "Board_Rectangle") & (~meta_arr[:, 2].astype(bool))
    mask_board = meta_arr[:, 2].astype(bool)
    mask_table = (meta_arr[:, 0] == "Rectangle")
    mask_sq = (meta_arr[:, 0] == "Square")
    mask_board_rect = (meta_arr[:, 0] == "Board_Rectangle")
    mask_all = np.ones(len(raw_cm), dtype=bool)

    groups = [
        ("(a) LOS Condition", raw_cm[mask_los], pred_cm[mask_los], corr_cm[mask_los]),
        ("(b) Board NLOS Condition", raw_cm[mask_board], pred_cm[mask_board], corr_cm[mask_board]),
        ("(c) Table NLOS Condition", raw_cm[mask_table], pred_cm[mask_table], corr_cm[mask_table]),
        ("(d) Multipath / Corner Condition", raw_cm[mask_sq], pred_cm[mask_sq], corr_cm[mask_sq]),
        ("(e) Board Rectangle Scenario", raw_cm[mask_board_rect], pred_cm[mask_board_rect], corr_cm[mask_board_rect]),
        ("(f) Overall (All Scenarios)", raw_cm[mask_all], pred_cm[mask_all], corr_cm[mask_all]),
    ]
    return groups


def plot_fig10_paper2(groups):
    """Draws 6 subplots with Red, Blue, Orange histograms following Paper 2 Fig. 10."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), dpi=200)
    axes = axes.flatten()

    c_raw = "#d62728"   # Red (Raw error)
    c_pred = "#1f77b4"  # Blue (Predicted error)
    c_corr = "#ff7f0e"  # Orange (Corrected error)

    for idx, (title, raw, pred, corr) in enumerate(groups):
        ax = axes[idx]

        lo = np.percentile(np.concatenate([raw, pred, corr]), 0.5)
        hi = np.percentile(np.concatenate([raw, pred, corr]), 99.5)
        lo = min(lo, -30)
        hi = max(hi, 60)
        bins = np.linspace(lo, hi, 55)

        # 1. Raw errors (Red)
        ax.hist(raw, bins=bins, density=True, histtype="stepfilled", alpha=0.30,
                color=c_raw, label="Raw error")
        ax.hist(raw, bins=bins, density=True, histtype="step", lw=1.5, color=c_raw)

        # 2. Predicted errors (Blue)
        ax.hist(pred, bins=bins, density=True, histtype="stepfilled", alpha=0.30,
                color=c_pred, label="Predicted error")
        ax.hist(pred, bins=bins, density=True, histtype="step", lw=1.5, color=c_pred)

        # 3. Corrected errors (Orange)
        ax.hist(corr, bins=bins, density=True, histtype="stepfilled", alpha=0.50,
                color=c_corr, label="Corrected error")
        ax.hist(corr, bins=bins, density=True, histtype="step", lw=1.8, color=c_corr)

        ax.axvline(0, color="black", linestyle="--", linewidth=1.2, alpha=0.7)

        sub_tag = f"({chr(97 + idx)})"
        ax.text(0.03, 0.90, sub_tag, transform=ax.transAxes, fontsize=12, weight="bold",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax.set_xlabel("Ranging Error (cm)", fontsize=10.5, weight="bold")
        ax.set_ylabel("Probability Density", fontsize=10.5, weight="bold")
        ax.set_xlim(lo, hi)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)

    fig.tight_layout()

    save_path = OUT / "fig_paper2_hist_occlusions.png"
    fig.savefig(save_path, bbox_inches="tight")
    paper_fig_dir = ROOT / "Paper/figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_fig_dir / "fig_paper2_hist_occlusions.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved figure to: {save_path} and {paper_fig_dir / 'fig_paper2_hist_occlusions.png'}")


if __name__ == "__main__":
    groups = extract_ranging_data()
    plot_fig10_paper2(groups)
    print("[*] Done plotting Fig. 10 Paper 2 style!")
