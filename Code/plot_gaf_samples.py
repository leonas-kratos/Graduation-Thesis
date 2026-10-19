#!/usr/bin/env python3
"""
plot_gaf_samples.py
Trích xuất tín hiệu CIR (50 mẫu) và sinh ma trận ảnh Gramian Angular Field (GAF)
cho 3 trạng thái: LOS, Board, Table theo đúng công thức của Paper 3 (IEEE IoTJ 2025).
"""

import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def compute_gasf(x_cir):
    """
    Tính Gramian Angular Summation Field (GASF) cho 1 mẫu 1D (L=50).
    Công thức:
      x_norm = (x - min) / (max - min) in [0, 1]
      phi = arccos(x_norm) in [0, pi]
      GASF = cos(phi_i + phi_j) = cos(phi_i)*cos(phi_j) - sin(phi_i)*sin(phi_j)
    """
    x_min = np.min(x_cir)
    x_max = np.max(x_cir)
    denom = max(1e-7, x_max - x_min)
    x_norm = np.clip((x_cir - x_min) / denom, 0.0, 1.0)
    phi = np.arccos(x_norm)
    
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    gasf = np.outer(cos_phi, cos_phi) - np.outer(sin_phi, sin_phi)
    return gasf, x_norm

def main():
    split_path = Path("Data/splits/split_random_14sessions_phy7.npz")
    if not split_path.exists():
        print(f"Error: {split_path} not found")
        return
    
    data = np.load(split_path)
    X_te = data["X_te"]
    y_te = data["y_te"]

    # Lấy các mẫu đại diện cho 3 nhãn:
    # 0 = LOS, 1 = Board, 4 = Table
    classes = [
        (0, "LOS (Line-of-Sight)", "#2ecc71"),
        (1, "Board (Wood Board)",  "#e74c3c"),
        (4, "Table (Wood Desk)",   "#f39c12")
    ]

    # Lấy mẫu trung bình hoặc mẫu đại diện tiêu biểu (median/mean)
    samples_1d = {}
    samples_gasf = {}

    for label_id, label_name, color in classes:
        mask = (y_te == label_id)
        cir_samples = X_te[mask, :50]
        # Lấy mẫu trung bình để thấy rõ đặc tính vật lý đặc trưng của kênh
        mean_cir = np.mean(cir_samples, axis=0)
        gasf, _ = compute_gasf(mean_cir)
        samples_1d[label_id] = mean_cir
        samples_gasf[label_id] = gasf

    # Thiết lập đồ thị publication-ready style IEEE
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=300)
    
    # Hàng 1: Dạng sóng 1D CIR (50 mẫu quanh First Path)
    for col_idx, (label_id, label_name, color) in enumerate(classes):
        ax = axes[0, col_idx]
        cir = samples_1d[label_id]
        ax.plot(np.arange(50), cir, color=color, lw=2.2, label=label_name)
        ax.axvline(2, color="gray", linestyle="--", alpha=0.7, label="First Path index (FP-2)")
        ax.set_title(f"1D CIR Waveform: {label_name}", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Sample Index (relative to First Path)", fontsize=10)
        ax.set_ylabel("Amplitude (raw / scaled)", fontsize=10)
        ax.set_xlim(0, 49)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    # Hàng 2: Bản đồ nhiệt 2D GAF (Gramian Angular Field - 50x50)
    cmap = "plasma" # Colormap chuẩn tương tự Paper 3
    for col_idx, (label_id, label_name, color) in enumerate(classes):
        ax = axes[1, col_idx]
        gasf = samples_gasf[label_id]
        im = ax.imshow(gasf, cmap=cmap, origin="lower", vmin=-1.0, vmax=1.0)
        ax.set_title(f"2D GAF Image (GASF): {label_name}", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Time Index $i$", fontsize=10)
        ax.set_ylabel("Time Index $j$", fontsize=10)
        # Thêm colorbar nhỏ
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    plt.suptitle("Gramian Angular Field (GAF) Transformation for UWB Channel States\n(Paper 3 - Zhu et al., IEEE IoTJ 2025 Architecture)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    out_dir = Path("result/Moving/Target_Papers_Style_Plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "fig_gaf_los_board_table.png"
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã lưu ảnh GAF tại: {out_file}")

if __name__ == "__main__":
    main()
