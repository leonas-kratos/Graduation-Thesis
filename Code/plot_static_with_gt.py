#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vẽ biểu đồ histogram phân phối sai số đo khoảng cách tĩnh từ thư mục Data/Static_With_GT:
- Cùng khoảng cách Ground Truth d = 3300 mm (3.3 m)
- 3 điều kiện: LOS, Bàn, Bảng
- Yêu cầu: Không có title, chỉ có legend, trục x y tiếng Việt.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Cấu hình font tiếng Việt và hiển thị
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path("/run/media/leonas/DATA/Graduation-Thesis/Data/Static_With_GT")
IMG_DIR = Path("/run/media/leonas/DATA/Graduation-Thesis/KLTN/images")

df_los = pd.read_csv(DATA_DIR / "LOS_3300.csv")
df_board = pd.read_csv(DATA_DIR / "BOARD_3300.csv")
df_table = pd.read_csv(DATA_DIR / "TABLE_3300.csv")

# Biểu đồ Histogram / Phân phối mật độ xác suất
fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
bins = np.linspace(-30, 80, 60)

for df, label, color in [
    (df_los, "LOS", "#2ecc71"),
    (df_table, "Bàn", "#f39c12"),
    (df_board, "Bảng", "#e74c3c")
]:
    err_cm = df["error_mm"].values / 10.0
    ax.hist(err_cm, bins=bins, alpha=0.4, color=color, label=label, density=True)
    ax.hist(err_cm, bins=bins, histtype="step", color=color, linewidth=1.8, density=True)

ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
ax.set_xlabel("Sai số đo cự ly (cm)", fontsize=11, weight="bold")
ax.set_ylabel("Mật độ xác suất", fontsize=11, weight="bold")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper right", fontsize=10.5, framealpha=0.9)
fig.tight_layout()

output_path = IMG_DIR / "static_error_hist.png"
fig.savefig(output_path)
plt.close(fig)

# Xóa các file thừa không cần giữ lại
for extra_file in ["static_error_samples.png", "static_error_cdf.png"]:
    p = IMG_DIR / extra_file
    if p.exists():
        p.unlink()

print(f"Đã cập nhật thành công: {output_path}")
