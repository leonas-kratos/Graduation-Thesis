#!/usr/bin/env python3
"""
plot_paper_additional_metrics.py
================================
Generates additional evaluation figures following IEEE IoTJ standards (Paper 1, 2, 3):
  1. Position of the target in x-direction and y-direction vs. Time (Paper 1 Fig. 6, 7, 11, 12).
  2. Error comparisons of UWB: e_x(t), e_y(t), and Euclidean error |e(t)| vs. Time (Paper 1 Fig. 4, 5, 9, 10).
  3. Box plot: Comparison of P2P and Contour error distributions across 4 methods (Paper 2 Fig. 12).
  4. Violin plot: Kernel density estimation + interquartile boxes (Paper 3 Fig. 3-6).
All labels, titles, and legends are in formal English.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
from plot_paper_style_metrics import load, METHODS, OUT, PAPER_FIG, TRAJ_TITLES

COLORS = {lab: col for lab, _, col in METHODS}
MM2M = 0.001   # mm -> m
MM2CM = 0.1    # mm -> cm


def fig_position_xy_time(data):
    """
    Position of the target in x-direction and y-direction vs Time (s).
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 11), dpi=220, sharex=False)
    sub_tags = [["(a)", "(b)"], ["(c)", "(d)"], ["(e)", "(f)"]]
    
    for r, (tn, rec) in enumerate(data.items()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        t = rec["time"]
        gt_x = rec["gt"][:, 0] * MM2M
        gt_y = rec["gt"][:, 1] * MM2M
        
        # Column 1: X-direction
        ax_x = axes[r, 0]
        ax_x.plot(t, gt_x, "k--", lw=2.0, label="Reference (GT)", zorder=5)
        for lab, _, col in METHODS:
            est_x = gt_x + rec[lab]["ex"] * 0.01  # cm -> m
            is_our = "Ours" in lab
            lw = 2.2 if is_our else 1.2
            alpha = 0.95 if is_our else 0.75
            ax_x.plot(t, est_x, color=col, lw=lw, alpha=alpha, label=lab)
        
        ax_x.set_ylabel(f"{disp_title}\nPosition $x(t)$ (m)", fontsize=10.5, weight="bold")
        ax_x.text(0.02, 0.88, sub_tags[r][0], transform=ax_x.transAxes, fontsize=11, weight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_x.grid(True, ls="--", alpha=0.4)
        if r == 2:
            ax_x.set_xlabel("Time (s)", fontsize=11)
        ax_x.legend(loc="upper right", fontsize=8, framealpha=0.9)
        
        # Column 2: Y-direction
        ax_y = axes[r, 1]
        ax_y.plot(t, gt_y, "k--", lw=2.0, label="Reference (GT)", zorder=5)
        for lab, _, col in METHODS:
            est_y = gt_y + rec[lab]["ey"] * 0.01  # cm -> m
            is_our = "Ours" in lab
            lw = 2.2 if is_our else 1.2
            alpha = 0.95 if is_our else 0.75
            ax_y.plot(t, est_y, color=col, lw=lw, alpha=alpha, label=lab)
            
        ax_y.set_ylabel("Position $y(t)$ (m)", fontsize=10.5, weight="bold")
        ax_y.text(0.02, 0.88, sub_tags[r][1], transform=ax_y.transAxes, fontsize=11, weight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_y.grid(True, ls="--", alpha=0.4)
        if r == 2:
            ax_y.set_xlabel("Time (s)", fontsize=11)
        ax_y.legend(loc="upper right", fontsize=8, framealpha=0.9)
        
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_position_xy_time.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_position_xy_time.png'}")


def fig_error_comparisons_time(data):
    """
    Error comparisons of UWB: e_x(t), e_y(t), and Euclidean |e(t)| vs Time (s).
    """
    fig, axes = plt.subplots(3, 3, figsize=(18, 10.5), dpi=250)
    sub_tags = [
        ["(a)", "(b)", "(c)"],
        ["(d)", "(e)", "(f)"],
        ["(g)", "(h)", "(i)"]
    ]
    
    for r, (tn, rec) in enumerate(data.items()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        t = rec["time"]
        
        # 1. Error in x-direction
        ax_ex = axes[r, 0]
        ax_ex.axhline(0, c="k", lw=1.0, ls="-")
        for lab, _, col in METHODS:
            is_our = "Ours" in lab
            lw = 2.0 if is_our else 1.1
            alpha = 0.92 if is_our else 0.65
            ax_ex.plot(t, rec[lab]["ex"], color=col, lw=lw, alpha=alpha, label=lab)
        ax_ex.set_ylabel(f"{disp_title}\n$e_x(t)$ Error (cm)", fontsize=10, weight="bold")
        ax_ex.text(0.02, 0.88, sub_tags[r][0], transform=ax_ex.transAxes, fontsize=11, weight="bold",
                   bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_ex.grid(True, ls="--", alpha=0.4)
        ax_ex.set_ylim(-65, 65)
        if r == 2:
            ax_ex.set_xlabel("Time (s)", fontsize=10.5)
        ax_ex.legend(loc="upper right", fontsize=7.5)
        
        # 2. Error in y-direction
        ax_ey = axes[r, 1]
        ax_ey.axhline(0, c="k", lw=1.0, ls="-")
        for lab, _, col in METHODS:
            is_our = "Ours" in lab
            lw = 2.0 if is_our else 1.1
            alpha = 0.92 if is_our else 0.65
            ax_ey.plot(t, rec[lab]["ey"], color=col, lw=lw, alpha=alpha, label=lab)
        ax_ey.set_ylabel("$e_y(t)$ Error (cm)", fontsize=10, weight="bold")
        ax_ey.text(0.02, 0.88, sub_tags[r][1], transform=ax_ey.transAxes, fontsize=11, weight="bold",
                   bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_ey.grid(True, ls="--", alpha=0.4)
        ax_ey.set_ylim(-65, 65)
        if r == 2:
            ax_ey.set_xlabel("Time (s)", fontsize=10.5)
        ax_ey.legend(loc="upper right", fontsize=7.5)
        
        # 3. Total Euclidean error |e|
        ax_p2p = axes[r, 2]
        for lab, _, col in METHODS:
            is_our = "Ours" in lab
            lw = 2.0 if is_our else 1.1
            alpha = 0.92 if is_our else 0.65
            ax_p2p.plot(t, rec[lab]["p2p"], color=col, lw=lw, alpha=alpha, label=lab)
        ax_p2p.set_ylabel("Euclidean Error $\|e(t)\|_2$ (cm)", fontsize=10, weight="bold")
        ax_p2p.text(0.02, 0.88, sub_tags[r][2], transform=ax_p2p.transAxes, fontsize=11, weight="bold",
                    bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_p2p.grid(True, ls="--", alpha=0.4)
        ax_p2p.set_ylim(0, 80)
        if r == 2:
            ax_p2p.set_xlabel("Time (s)", fontsize=10.5)
        ax_p2p.legend(loc="upper right", fontsize=7.5)
        
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_error_comparisons_time.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_error_comparisons_time.png'} and {PAPER_FIG / 'fig_error_comparisons_time.png'}")


def fig_boxplot_errors(data):
    """
    Box plot of positioning errors (P2P and Contour) across methods.
    """
    rows_p2p = []
    rows_contour = []
    for tn, rec in data.items():
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        for lab, _, _ in METHODS:
            for v in rec[lab]["p2p"]:
                rows_p2p.append({"Trajectory": disp_title, "Method": lab, "Error_cm": v})
            for v in np.abs(rec[lab]["d"]):
                rows_contour.append({"Trajectory": disp_title, "Method": lab, "Error_cm": v})
                
    df_p2p = pd.DataFrame(rows_p2p)
    df_contour = pd.DataFrame(rows_contour)
    palette = [col for _, _, col in METHODS]
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), dpi=220)

    # Top row: P2P Error Box Plot
    for col_idx, tn in enumerate(data.keys()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        ax = axes[0, col_idx]
        sub = df_p2p[df_p2p["Trajectory"] == disp_title]
        sns.boxplot(data=sub, x="Method", y="Error_cm", palette=palette, ax=ax,
                    width=0.45, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
                    flierprops={"marker": "o", "markersize": 2, "alpha": 0.3})
        ax.set_title(f"{sub_tags[0][col_idx]} P2P Error: {disp_title}", fontsize=11, weight="bold")
        ax.set_ylabel("P2P Error $\|e\|_2$ (cm)" if col_idx == 0 else "")
        ax.set_xlabel("")
        ax.set_ylim(0, 75)
        ax.grid(True, ls="--", alpha=0.4)

    # Bottom row: Contour Error Box Plot
    for col_idx, tn in enumerate(data.keys()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        ax = axes[1, col_idx]
        sub = df_contour[df_contour["Trajectory"] == disp_title]
        sns.boxplot(data=sub, x="Method", y="Error_cm", palette=palette, ax=ax,
                    width=0.45, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
                    flierprops={"marker": "o", "markersize": 2, "alpha": 0.3})
        ax.set_title(f"{sub_tags[1][col_idx]} Contour Error: {disp_title}", fontsize=11, weight="bold")
        ax.set_ylabel("Contour Error $|d|$ (cm)" if col_idx == 0 else "")
        ax.set_xlabel("Method", fontsize=10.5, weight="bold")
        ax.set_ylim(0, 60)
        ax.grid(True, ls="--", alpha=0.4)

    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_boxplot_errors.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_boxplot_errors.png'}")


def fig_violinplot_errors(data):
    """
    Violin plot of positioning errors.
    """
    rows_p2p = []
    rows_contour = []
    for tn, rec in data.items():
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        for lab, _, _ in METHODS:
            for v in rec[lab]["p2p"]:
                rows_p2p.append({"Trajectory": disp_title, "Method": lab, "Error_cm": v})
            for v in np.abs(rec[lab]["d"]):
                rows_contour.append({"Trajectory": disp_title, "Method": lab, "Error_cm": v})
                
    df_p2p = pd.DataFrame(rows_p2p)
    df_contour = pd.DataFrame(rows_contour)
    palette = [col for _, _, col in METHODS]
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), dpi=220)

    # Top row: P2P Violin Plot
    for col_idx, tn in enumerate(data.keys()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        ax = axes[0, col_idx]
        sub = df_p2p[df_p2p["Trajectory"] == disp_title]
        sns.violinplot(data=sub, x="Method", y="Error_cm", palette=palette, ax=ax,
                       inner="quartile", cut=0, linewidth=1.2)
        ax.set_title(f"{sub_tags[0][col_idx]} P2P Error Density: {disp_title}", fontsize=11, weight="bold")
        ax.set_ylabel("P2P Error $\|e\|_2$ (cm)" if col_idx == 0 else "")
        ax.set_xlabel("")
        ax.set_ylim(0, 75)
        ax.grid(True, ls="--", alpha=0.4)

    # Bottom row: Contour Violin Plot
    for col_idx, tn in enumerate(data.keys()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        ax = axes[1, col_idx]
        sub = df_contour[df_contour["Trajectory"] == disp_title]
        sns.violinplot(data=sub, x="Method", y="Error_cm", palette=palette, ax=ax,
                       inner="quartile", cut=0, linewidth=1.2)
        ax.set_title(f"{sub_tags[1][col_idx]} Contour Error Density: {disp_title}", fontsize=11, weight="bold")
        ax.set_ylabel("Contour Error $|d|$ (cm)" if col_idx == 0 else "")
        ax.set_xlabel("Method", fontsize=10.5, weight="bold")
        ax.set_ylim(0, 60)
        ax.grid(True, ls="--", alpha=0.4)

    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_violinplot_errors.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_violinplot_errors.png'}")


def main():
    print("[*] Loading trajectory estimates...")
    data = load()
    
    print("[1/4] Generating Position X(t) & Y(t) tracking figures...")
    fig_position_xy_time(data)
    
    print("[2/4] Generating Error comparisons of UWB over time...")
    fig_error_comparisons_time(data)
    
    print("[3/4] Generating Box plot of positioning errors...")
    fig_boxplot_errors(data)
    
    print("[4/4] Generating Violin plot of positioning errors...")
    fig_violinplot_errors(data)
    
    print("Done generating all additional paper-style figures!")


if __name__ == "__main__":
    main()

