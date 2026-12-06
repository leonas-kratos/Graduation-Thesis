#!/usr/bin/env python3
"""
plot_trajectories_comparison.py
===============================
Vẽ và đối chiếu 2D Trajectory giữa:
1. File thực nghiệm Real-time mới nhất hôm nay: HCN_combo6.csv
2. File thực nghiệm cũ trong Luận văn: Rectangle_315G2_8294x3609.csv (trajectory_estimates.csv)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 1. Đọc dữ liệu hôm nay
csv_new = Path("/run/media/leonas/DATA/Graduation-Thesis/Data/Moving/HCN_combo6.csv")
df_new = pd.read_csv(csv_new)

# Cắt bỏ 50 mẫu warmup ban đầu nếu xe đứng yên
if "elapsed_sec" in df_new.columns:
    df_new_valid = df_new[df_new["elapsed_sec"] > 1.0].copy()
else:
    df_new_valid = df_new.iloc[50:].copy()

# 2. Đọc dữ liệu cũ
csv_old = Path("/run/media/leonas/DATA/Graduation-Thesis/result/Moving/Point_to_Point/Rectangle/trajectory_estimates.csv")
df_old = pd.read_csv(csv_old)

# Tọa độ Anchor phòng 315-G2 (đơn vị: mét)
anchors_m = {
    "A1 (0x1001)": (0.0, 0.0),
    "A2 (0x1002)": (0.0, 5.909),
    "A3 (0x1003)": (10.236, 5.909),
    "A4 (0x1004)": (10.236, 0.0)
}

# Khởi tạo khung hình 2 đồ thị so sánh (Side-by-side)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=250)

# ── SUBPLOT 1: THỰC NGHIỆM HÔM NAY (HCN_combo6.csv) ──
ax1.set_title("HÔM NAY: Real-time Drive (HCN_combo6.csv - 8.59m x 3.17m)\n[RMSE: CNN-EKF = 16.1 cm | Median = 9.7 cm]", 
              fontsize=12, weight="bold", pad=12)

# Ground truth hôm nay
gt_x0, gt_y0, gt_lx, gt_ly = 0.301, 0.789, 8.590, 3.170
rect_gt_new = patches.Rectangle((gt_x0, gt_y0), gt_lx, gt_ly, linewidth=2.5, 
                                edgecolor="black", facecolor="none", linestyle="--", label="Ground Truth (8.59m × 3.17m)", zorder=10)
ax1.add_patch(rect_gt_new)

# Vẽ các quỹ đạo hôm nay (chuyển sang mét)
# LSE Thô (lấy mẫu thưa để không rối đồ thị)
step = 4
ax1.scatter(df_new_valid["X_LSE_RAW_mm"].values[::step*3] * 0.001, 
            df_new_valid["Y_LSE_RAW_mm"].values[::step*3] * 0.001, 
            s=4, color="#b0b0b0", alpha=0.35, label="1. LSE Thô (RMSE: 91.3 cm)", zorder=1)

ax1.plot(df_new_valid["X_SFEKF_mm"].values[::step] * 0.001, 
         df_new_valid["Y_SFEKF_mm"].values[::step] * 0.001, 
         color="#ff7f0e", linewidth=1.5, alpha=0.7, label="2. SF-EKF Thô (RMSE: 61.1 cm)", zorder=2)

ax1.plot(df_new_valid["X_CNNEKF_mm"].values[::step] * 0.001, 
         df_new_valid["Y_CNNEKF_mm"].values[::step] * 0.001, 
         color="#1f77b4", linewidth=2.0, alpha=0.9, label="4. CNN-EKF w/o Classify (RMSE: 17.4 cm)", zorder=3)

if "X_FGOEKF_mm" in df_new_valid.columns:
    ax1.plot(df_new_valid["X_FGOEKF_mm"].values[::step] * 0.001, 
             df_new_valid["Y_FGOEKF_mm"].values[::step] * 0.001, 
             color="#2ca02c", linewidth=2.2, alpha=0.9, label="5. FGO-EKF Live Pi (RMSE: 19.7 cm)", zorder=4)

# Điểm xuất phát P1
ax1.plot(gt_x0, gt_y0, marker="o", markersize=9, color="crimson", zorder=12)
ax1.text(gt_x0 + 0.15, gt_y0 - 0.25, "P1 (Start/End)\n(0.30m, 0.79m)", fontsize=9, weight="bold", color="crimson")

# Đỉnh P2, P3, P4
ax1.text(gt_x0 + gt_lx - 1.2, gt_y0 - 0.25, "P2 (8.89m, 0.79m)", fontsize=9, weight="bold")
ax1.text(gt_x0 + gt_lx - 1.2, gt_y0 + gt_ly + 0.15, "P3 (8.89m, 3.96m)", fontsize=9, weight="bold")
ax1.text(gt_x0 + 0.15, gt_y0 + gt_ly + 0.15, "P4 (0.30m, 3.96m)", fontsize=9, weight="bold")


# ── SUBPLOT 2: THỰC NGHIỆM CŨ TRONG BÀI BÁO (Large Rectangle) ──
ax2.set_title("FILE CŨ TRONG LUẬN VĂN: Rectangle_315G2_8294x3609.csv\n[RMSE: CNN-EKF = 18.5 cm | Median = 13.8 cm]", 
              fontsize=12, weight="bold", pad=12)

# Ground truth cũ
gt_old_m = df_old[["GT_X", "GT_Y"]].values * 0.001
ax2.plot(gt_old_m[:, 0], gt_old_m[:, 1], color="black", linewidth=2.5, linestyle="--", label="Ground Truth (8.29m × 3.61m)", zorder=10)

# Các thuật toán file cũ
ax2.plot(df_old["SF-EKF_X"].values * 0.001, df_old["SF-EKF_Y"].values * 0.001, 
         color="#ff7f0e", linewidth=1.5, alpha=0.7, label="SF-EKF Thô (RMSE: 34.3 cm)", zorder=2)

ax2.plot(df_old["CNN-EKF_X"].values * 0.001, df_old["CNN-EKF_Y"].values * 0.001, 
         color="#1f77b4", linewidth=2.0, alpha=0.9, label="CNN-EKF (RMSE: 18.5 cm)", zorder=3)

if "Pure-FGO_Không_EKF_X" in df_old.columns:
    ax2.plot(df_old["Pure-FGO_Không_EKF_X"].values * 0.001, df_old["Pure-FGO_Không_EKF_Y"].values * 0.001, 
             color="#9467bd", linewidth=1.8, alpha=0.8, label="Pure-FGO (RMSE: 16.1 cm)", zorder=4)

if "FGO-EKF_Đề_xuất_X" in df_old.columns:
    ax2.plot(df_old["FGO-EKF_Đề_xuất_X"].values * 0.001, df_old["FGO-EKF_Đề_xuất_Y"].values * 0.001, 
             color="#2ca02c", linewidth=2.2, alpha=0.9, label="FGO-EKF Đề xuất (RMSE: 14.4 cm)", zorder=5)

# Điểm xuất phát P1 cũ
ax2.plot(gt_old_m[0, 0], gt_old_m[0, 1], marker="o", markersize=9, color="crimson", zorder=12)
ax2.text(gt_old_m[0, 0] + 0.15, gt_old_m[0, 1] - 0.25, "P1 (Start/End)\n(0.30m, 0.79m)", fontsize=9, weight="bold", color="crimson")


# Thiết lập chung cho cả 2 Subplot
for ax in [ax1, ax2]:
    # Vẽ 4 Anchor DWM1000
    for name, (ax_x, ax_y) in anchors_m.items():
        ax.scatter(ax_x, ax_y, marker="s", s=110, color="crimson", edgecolor="black", linewidth=1.5, zorder=15)
        offset_y = 0.25 if ax_y > 3.0 else -0.35
        offset_x = 0.15 if ax_x < 5.0 else -1.8
        ax.text(ax_x + offset_x, ax_y + offset_y, name, fontsize=8.5, weight="bold", 
                bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.75), zorder=16)

    # Vùng chướng ngại vật bàn thí nghiệm (Table Obstacle Zone gần Anchor 2 & 3)
    table_zone = patches.Rectangle((3.5, 4.2), 5.5, 1.6, linewidth=1.2, 
                                   edgecolor="peru", facecolor="peru", alpha=0.2, hatch="//", label="Vùng Bàn Thí Nghiệm (NLOS)")
    ax.add_patch(table_zone)

    ax.set_xlim(-0.8, 11.2)
    ax.set_ylim(-0.8, 6.8)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_xlabel("Tọa độ X (mét)", fontsize=11, weight="bold")
    ax.set_ylabel("Tọa độ Y (mét)", fontsize=11, weight="bold")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

fig.tight_layout()

# Lưu đồ thị ra các thư mục
out_paths = [
    Path("/run/media/leonas/DATA/Graduation-Thesis/forPi/trajectory_comparison.png"),
    Path("/home/leonas/.gemini/antigravity-cli/brain/2e417694-8569-4fd7-8887-15ec96a3f989/trajectory_comparison.png")
]

for p in out_paths:
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight")
    print(f"[+] Đã xuất file đồ thị: {p.resolve()}")

plt.close(fig)
