#!/usr/bin/env python3
"""
plot_experimental_setup.py
Generates publication-quality schematic of the experimental setup:
  (a) Laboratory environment (Room 315-G2, 10.24m x 5.91m) with anchors A1..A4,
      obstacles (wooden board, table), and the 3 robot trajectories.
  (b) Hardware and localization architecture (Robot platform, Raspberry Pi 4,
      STM32F401RET6 MCU profiling bench).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_PAPER = ROOT / "Paper/figures"
OUT_PAPER.mkdir(parents=True, exist_ok=True)

fig = plt.figure(figsize=(14, 5.8), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.22)

# ==============================================================================
# SUBPLOT (a): Laboratory Environment & Obstacles
# ==============================================================================
ax0 = fig.add_subplot(gs[0])

# Room boundary
room_w, room_h = 10.236, 5.909
ax0.plot([0, room_w, room_w, 0, 0], [0, 0, room_h, room_h, 0],
         color="#2c3e50", ls="-", lw=2.2, label="Room Perimeter (10.24 × 5.91 m)")

# Anchors
anchors = {
    "$A_1$ (0, 0)": (0.0, 0.0),
    "$A_2$ (0, 3.62)": (0.0, 3.618),
    "$A_3$ (8.29, 3.61)": (8.294, 3.609),
    "$A_4$ (8.29, 0.01)": (8.286, 0.007),
}
for name, (ax_x, ax_y) in anchors.items():
    ax0.plot(ax_x, ax_y, "^", color="#c0392b", ms=11, markeredgecolor="black", zorder=8)
    dy = 0.28 if ax_y > 2.0 else -0.42
    dx = 0.35 if ax_x < 5.0 else -0.45
    ax0.text(ax_x + dx, ax_y + dy, name, fontsize=9.5, weight="bold", color="#962d22",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#fadbd8", edgecolor="#c0392b", alpha=0.85), zorder=9)

# Obstacle 1: Table Obstacle (Rectangle trajectory)
table_rect = patches.Rectangle((3.5, 1.2), 2.2, 1.4, linewidth=1.5,
                               edgecolor="#d35400", facecolor="#f8c471", alpha=0.65, zorder=3)
ax0.add_patch(table_rect)
ax0.text(4.6, 1.9, "Laboratory Table\n(Soft NLOS)", fontsize=8.5, weight="bold",
         ha="center", va="center", color="#7e5109", zorder=4)

# Obstacle 2: Wooden Board (Blocking A3 and A4)
board_rect = patches.Rectangle((6.8, 0.4), 0.35, 3.0, linewidth=1.8,
                               edgecolor="#78281f", facecolor="#922b21", alpha=0.8, zorder=5)
ax0.add_patch(board_rect)
ax0.text(7.0, 3.6, "Wooden Board\n(Hard NLOS, 50 mm)", fontsize=8.5, weight="bold",
         ha="center", color="#78281f", zorder=6)

# Trajectories
# 1. Square Path (2.4 x 3.6 m)
sq_x = [0.8, 3.2, 3.2, 0.8, 0.8]
sq_y = [0.8, 0.8, 4.4, 4.4, 0.8]
ax0.plot(sq_x, sq_y, color="#2980b9", ls="--", lw=1.8, label="Square Path (2.4 × 3.6 m)", zorder=4)

# 2. Large Rectangle (8.3 x 3.6 m)
rect_x = [0.5, 8.8, 8.8, 0.5, 0.5]
rect_y = [0.4, 0.4, 4.0, 4.0, 0.4]
ax0.plot(rect_x, rect_y, color="#27ae60", ls="-.", lw=1.8, label="Large Rectangle (8.3 × 3.6 m)", zorder=4)

# 3. Board Rectangle (6.0 x 3.4 m)
board_x = [0.6, 6.6, 6.6, 0.6, 0.6]
board_y = [0.5, 0.5, 3.9, 3.9, 0.5]
ax0.plot(board_x, board_y, color="#8e44ad", ls=":", lw=2.2, label="Board Obstacle Path (6.0 × 3.4 m)", zorder=4)

# Robot Start / Waypoint
ax0.plot(0.6, 0.5, "o", color="#d35400", ms=8, markeredgecolor="black", zorder=7)
ax0.text(0.6, 0.1, "Robot Start ($P_1$)", fontsize=9, weight="bold", color="#d35400", zorder=7)

ax0.set_xlim(-1.2, 11.5)
ax0.set_ylim(-1.0, 6.8)
ax0.set_aspect("equal")
ax0.grid(True, ls="--", alpha=0.4)
ax0.set_xlabel("Room Coordinate $X$ (m)", fontsize=10.5, weight="bold")
ax0.set_ylabel("Room Coordinate $Y$ (m)", fontsize=10.5, weight="bold")
ax0.set_title("(a) Experimental Laboratory Testbed (Room 315-G2)", fontsize=11.5, weight="bold")
ax0.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=8.2, framealpha=0.92)

# ==============================================================================
# SUBPLOT (b): Hardware & Software Architecture Diagram
# ==============================================================================
ax1 = fig.add_subplot(gs[1])
ax1.axis("off")

# Draw structured hardware / pipeline boxes
def draw_box(ax, x, y, w, h, title, items, bg_col, edge_col):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                  linewidth=1.6, edgecolor=edge_col, facecolor=bg_col)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.08, title, fontsize=9.5, weight="bold",
            ha="center", va="top", color=edge_col)
    for i, it in enumerate(items):
        ax.text(x + 0.04, y + h - 0.22 - i * 0.11, it, fontsize=8.2, color="#2c3e50")

# 1. Physical Sensing Layer
draw_box(ax1, 0.05, 0.68, 0.90, 0.28,
         "1. Robot Hardware Platform",
         ["• Differential-drive chassis with optical wheel encoders (Odometry @ 20.24 Hz)",
          "• DecaWave DWM1001-DEV onboard tag ($h_{tag} = 0.277$ m, $h_{diff} = 0.923$ m)",
          "• Host Computer: Raspberry Pi 4 (Quad-Core ARM Cortex-A72 @ 1.5 GHz)"],
         "#ebf5fb", "#2980b9")

# Arrow
ax1.annotate("", xy=(0.5, 0.66), xytext=(0.5, 0.68),
             arrowprops=dict(arrowstyle="->", lw=2, color="#2c3e50"))

# 2. Onboard Localization Engine (Pi 4)
draw_box(ax1, 0.05, 0.34, 0.90, 0.31,
         "2. Onboard Localization Pipeline (Raspberry Pi 4)",
         ["• Tiny 1D-CNN Front-End: 57-D CIR/diagnostic input -> Bias rectification",
          "• Adaptive Covariance Scaling Law: $R_{i,k}$ scaled by $p_{LOS}$, GDOP, $\chi^2$ gate",
          "• EKF Recursive Prior: Global state anchor $\Omega_{prior} = (P_{pred})^{-1}$",
          "• Sliding-Window FGO ($N=4$ poses): Robust Cauchy Gauss-Newton (<0.82 ms)"],
         "#eafaf1", "#27ae60")

# Arrow
ax1.annotate("", xy=(0.5, 0.32), xytext=(0.5, 0.34),
             arrowprops=dict(arrowstyle="->", lw=2, color="#2c3e50"))

# 3. Edge MCU Profiling Bench (STM32F4)
draw_box(ax1, 0.05, 0.02, 0.90, 0.29,
         "3. Edge MCU Profiling Testbench (STM32F401RET6)",
         ["• ARM Cortex-M4 @ 84 MHz, 512 KB Flash, 96 KB SRAM",
          "• Multi-task Depthwise 1D-CNN quantized to full-integer INT8 (X-CUBE-AI)",
          "• Benchmark: 17.92 KB Flash (3.5%), 4.2 KB RAM (4.4%), 0.414 ms / inference",
          "• Validates real-time edge execution feasibility on low-power IoT microcontrollers"],
         "#fef9e7", "#b7950b")

ax1.set_title("(b) Hardware Platform & Deployment Architecture", fontsize=11.5, weight="bold")

plt.tight_layout()
plt.savefig(OUT_PAPER / "fig_experimental_setup.png", bbox_inches="tight")
plt.close()
print(f"[+] Saved experimental setup figure to: {OUT_PAPER / 'fig_experimental_setup.png'}")
