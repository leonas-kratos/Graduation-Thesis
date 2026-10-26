#!/usr/bin/env python3
"""
plot_cir_3labels.py
Plots 3 distinct subplots with 3 labels for CIR:
  (a) Line-of-Sight (LOS, Label 0)
  (b) Table Obstacle (Soft NLOS, Label 1)
  (c) Wooden Board Obstacle (Hard NLOS, Label 2)
Highlights the First Path (FP) index and the 50-tap input window.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_PAPER = ROOT / "Paper/figures"
OUT_STATIC = ROOT / "result/static"
OUT_PAPER.mkdir(parents=True, exist_ok=True)
OUT_STATIC.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)

FILES = [
    ("LOS",   "Line-of-Sight (LOS, Label 0)",            "#2ecc71", ROOT / "Data/Day1/LOS_Static_315G2.csv"),
    ("TABLE", "Table Obstacle NLOS (Label 1)",           "#e67e22", ROOT / "Data/Day1/TABLE_Static_315G2.csv"),
    ("BOARD", "Wooden Board Obstacle Hard-NLOS (Label 2)", "#e74c3c", ROOT / "Data/Day1/BOARD_Static_315G2.csv"),
]

# Pick a representative sample for each
fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), dpi=300, sharex=True, sharey=True)
sub_tags = ["(a)", "(b)", "(c)"]

FP_PRE = 2
FP_POST = 48
N_WIN = 50

for idx, (code, title_str, col, fpath) in enumerate(FILES):
    ax = axes[idx]
    df = pd.read_csv(fpath)
    
    # Select a steady median sample
    cir_cols = [f"CIR{i}" for i in range(1016)]
    sample_idx = 100
    row = df.iloc[sample_idx]
    
    fp_idx = int(row["FP_IDX"])
    cir_vals = row[cir_cols].values.astype(float)
    
    # Zoom around FP: [fp_idx - 15, fp_idx + 65]
    x_start = max(0, fp_idx - 12)
    x_end = min(1016, fp_idx + 60)
    
    x = np.arange(x_start, x_end)
    y = cir_vals[x_start:x_end]
    
    # Window range
    win_start = fp_idx - FP_PRE
    win_end = fp_idx + FP_POST
    
    # Plot CIR waveform
    ax.plot(x, y, color=col, lw=1.6, label="CIR Waveform", zorder=3)
    
    # Highlight 50-tap input window
    ax.axvspan(win_start, win_end, color=col, alpha=0.15, label=f"50-tap Input Window [{win_start}:{win_end}]", zorder=1)
    
    # Mark First Path (FP) index
    ax.axvline(fp_idx, color="black", ls="--", lw=1.5, label=f"First Path (FP={fp_idx})", zorder=4)
    
    # Peak index
    peak_idx = x_start + np.argmax(y)
    peak_val = np.max(y)
    ax.plot(peak_idx, peak_val, "o", color="#c0392b", ms=5, label=f"Peak Amplitude ({int(peak_val)})", zorder=5)
    
    ax.text(0.02, 0.86, sub_tags[idx], transform=ax.transAxes, fontsize=11, weight="bold",
            bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.85))
    ax.set_ylabel("CIR Amplitude", fontsize=10, weight="bold")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax.set_xlim(x_start, x_end)

axes[-1].set_xlabel("CIR Tap Index", fontsize=10.5, weight="bold")
plt.tight_layout()

for out_dir in [OUT_PAPER, OUT_STATIC]:
    plt.savefig(out_dir / "cir_3labels.png", bbox_inches="tight")
    plt.savefig(out_dir / "cir_overlay.png", bbox_inches="tight")

plt.close()
print("[+] Generated 3-label CIR figure: cir_3labels.png & cir_overlay.png")
