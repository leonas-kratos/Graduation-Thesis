#!/usr/bin/env python3
"""
plot_paper_style_metrics.py
===========================
Generates paper-style evaluation plots following IEEE IoTJ standards (Paper 1, 2, 3):
  1. 2D Trajectories of the target in real coordinates (X-Y plane with anchors).
  2. P2P error scatter plot (CEP50/CEP95 circles).
  3. Contour (cross-track) error along the path (arc length s).
  4. Error distribution histograms (P2P and Contour).
  5. Empirical CDF curves (P2P and Contour).
All labels, titles, and legends are in formal English.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "result/Moving/Target_Papers_Style_Plots"
OUT.mkdir(parents=True, exist_ok=True)

PAPER_FIG = ROOT / "Paper/figures"
PAPER_FIG.mkdir(parents=True, exist_ok=True)

TRAJ = {
    "Board_Rectangle": ROOT / "result/Moving/Point_to_Point/Board_Rectangle/trajectory_estimates.csv",
    "Rectangle":       ROOT / "result/Moving/Point_to_Point/Rectangle/trajectory_estimates.csv",
    "Square":          ROOT / "result/Moving/Point_to_Point/Square/trajectory_estimates.csv",
}

TRAJ_TITLES = {
    "Board_Rectangle": "Board Rectangle (6.0 m × 3.4 m, Severe NLOS)",
    "Rectangle":       "Large Rectangle (8.3 m × 3.6 m, Table NLOS)",
    "Square":          "Square Path (2.4 m × 3.6 m, Multipath)",
}

ANCHORS = {
    "A1 (0, 0)":        np.array([0.0, 0.0]),
    "A2 (0, 5.91)":     np.array([0.0, 5.909]),
    "A3 (10.24, 5.91)": np.array([10.236, 5.909]),
    "A4 (10.24, 0)":    np.array([10.236, 0.0]),
}

# (Label, CSV column prefix, color)
METHODS = [
    ("SF-EKF",          "SF-EKF",             "#e74c3c"),
    ("CNN-EKF",         "CNN-EKF",            "#3498db"),
    ("Pure-FGO",        "Pure-FGO_Không_EKF", "#e67e22"),
    ("Proposed (Ours)", "FGO-EKF_Đề_xuất",    "#27ae60"),
]
MM2CM = 0.1


def gt_polyline(gt):
    """Ground truth polyline without duplicated consecutive vertices."""
    keep = [0]
    for i in range(1, len(gt)):
        if np.linalg.norm(gt[i] - gt[keep[-1]]) > 1.0:
            keep.append(i)
    return gt[keep]


def contour_frame(poly, pts):
    """Computes arc length s [mm] and signed cross-track distance d [mm]."""
    a, b = poly[:-1], poly[1:]
    seg = b - a
    L = np.linalg.norm(seg, axis=1)
    ok = L > 1e-9
    a, b, seg, L = a[ok], b[ok], seg[ok], L[ok]
    cum = np.concatenate([[0.0], np.cumsum(L)[:-1]])
    t = seg / L[:, None]
    s_out = np.zeros(len(pts))
    d_out = np.zeros(len(pts))
    for i, p in enumerate(pts):
        w = p - a
        u = np.clip(np.einsum("ij,ij->i", w, t) / L, 0.0, 1.0)
        proj = a + u[:, None] * seg
        dv = p - proj
        dist = np.linalg.norm(dv, axis=1)
        j = int(np.argmin(dist))
        cross = t[j, 0] * dv[j, 1] - t[j, 1] * dv[j, 0]  # >0: left
        d_out[i] = np.sign(cross) * dist[j] if cross != 0 else dist[j]
        s_out[i] = cum[j] + u[j] * L[j]
    return s_out, d_out


def load():
    data = {}
    for name, p in TRAJ.items():
        df = pd.read_csv(p)
        gt = df[["GT_X", "GT_Y"]].values
        poly = gt_polyline(gt)
        rec = {"time": df["time_sec"].values, "gt": gt}
        for lab, col, _ in METHODS:
            est = df[[f"{col}_X", f"{col}_Y"]].values
            e = (est - gt) * MM2CM                       # P2P error vector [cm]
            s, d = contour_frame(poly, est)
            rec[lab] = {"ex": e[:, 0], "ey": e[:, 1], "p2p": np.hypot(e[:, 0], e[:, 1]),
                        "s": s / 1000.0, "d": d * MM2CM}  # s [m], d [cm]
        data[name] = rec
    return data


TRAJ_WAYPOINTS = {
    "Board_Rectangle": [
        ("P1", np.array([301, 789]) * 0.001),
        ("P2", np.array([6331, 789]) * 0.001),
        ("P3", np.array([6191, 4229]) * 0.001),
        ("P4", np.array([211, 4099]) * 0.001),
        ("P5", np.array([431, 849]) * 0.001),
    ],
    "Rectangle": [
        ("P1", np.array([301, 789]) * 0.001),
        ("P2", np.array([8595, 789]) * 0.001),
        ("P3", np.array([8595, 4398]) * 0.001),
        ("P4", np.array([301, 4398]) * 0.001),
    ],
    "Square": [
        ("P1", np.array([6163, 789]) * 0.001),
        ("P2", np.array([8563, 789]) * 0.001),
        ("P3", np.array([8563, 4407]) * 0.001),
        ("P4", np.array([6163, 4407]) * 0.001),
    ]
}


def fig_trajectories_2d(data):
    """
    2D Trajectories of the mobile robot in Room 315-G2 (10.24 m x 5.91 m).
    Plots reference ground truth, estimated trajectories, anchors A1..A4, and waypoints P1..P5.
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), dpi=250)
    sub_tags = ["(a)", "(b)", "(c)"]
    for idx, (tn, rec) in enumerate(data.items()):
        ax = axes[idx]
        gt_m = rec["gt"] * 0.001
        disp_title = TRAJ_TITLES.get(tn, tn)

        # Room boundary
        ax.plot([0, 10.236, 10.236, 0, 0], [0, 0, 5.909, 5.909, 0],
                color="#7f8c8d", ls=":", lw=1.2, alpha=0.7, zorder=1)

        # 1. Reference GT
        ax.plot(gt_m[:, 0], gt_m[:, 1], "k--", lw=2.2, label="Reference (GT)", zorder=4)

        # 2. Waypoints P1..P5
        waypoints = TRAJ_WAYPOINTS.get(tn, [])
        for wname, wpos in waypoints:
            color = "#d35400" if wname in ["P1", "P5"] else "black"
            ax.plot(wpos[0], wpos[1], "o", color=color, ms=6, markeredgecolor="white", mew=1.0, zorder=6)
            dx = 0.24 if "2" in wname or "3" in wname else -0.35
            dy = -0.35 if "1" in wname or "2" in wname or "5" in wname else 0.24
            if tn == "Board_Rectangle" and wname == "P5":
                dx, dy = 0.35, 0.22
            ax.text(wpos[0] + dx, wpos[1] + dy, wname,
                    fontsize=8.5, weight="bold", color=color, zorder=7,
                    bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor=color, alpha=0.88))

        # 3. Methods
        for lab, _, col in METHODS:
            est_m = gt_m + np.column_stack([rec[lab]["ex"], rec[lab]["ey"]]) * 0.01
            is_our = "Ours" in lab
            lw = 2.4 if is_our else 1.3
            alpha = 0.95 if is_our else 0.72
            ax.plot(est_m[:, 0], est_m[:, 1], color=col, lw=lw, alpha=alpha,
                    label=lab, zorder=5 if is_our else 2)

        # 4. Anchors
        for aname, apos in ANCHORS.items():
            ax.plot(apos[0], apos[1], "^", color="#c0392b", ms=9.5, markeredgecolor="black", zorder=8)
            dy_anc = 0.26 if apos[1] > 3.0 else -0.42
            ax.text(apos[0], apos[1] + dy_anc, aname, fontsize=8, ha="center", weight="bold", color="#962d22")

        ax.set_xlim(-1.0, 11.4)
        ax.set_ylim(-0.9, 7.1)
        ax.set_aspect("equal")
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_xlabel("Position X (m)", fontsize=11, weight="bold")
        if idx == 0:
            ax.set_ylabel("Position Y (m)", fontsize=11, weight="bold")
        ax.text(0.03, 0.92, sub_tags[idx], transform=ax.transAxes, fontsize=12, weight="bold",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3,
                  fontsize=8.0, framealpha=0.92, columnspacing=0.8, handlelength=1.5)

    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_trajectories_2d.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_trajectories_2d.png'} and {PAPER_FIG / 'fig_trajectories_2d.png'}")


def fig_p2p_scatter(data):
    """P2P Error Scatter Plot: e_x vs e_y with CEP50 and CEP95 circles."""
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.5), dpi=220)
    th = np.linspace(0, 2 * np.pi, 300)
    for r, (tn, rec) in enumerate(data.items()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        for c, (lab, _, col) in enumerate(METHODS):
            ax = axes[r, c]
            m = rec[lab]
            ax.scatter(m["ex"], m["ey"], s=6, c=col, alpha=0.35, linewidths=0, label="Epoch error")
            r50, r95 = np.percentile(m["p2p"], [50, 95])
            ax.plot(r50 * np.cos(th), r50 * np.sin(th), "k-", lw=1.4, label=f"CEP50 ({r50:.1f} cm)")
            ax.plot(r95 * np.cos(th), r95 * np.sin(th), "k--", lw=1.4, label=f"CEP95 ({r95:.1f} cm)")
            ax.axhline(0, c="gray", lw=.7)
            ax.axvline(0, c="gray", lw=.7)
            ax.set_xlim(-60, 60)
            ax.set_ylim(-60, 60)
            ax.set_aspect("equal")
            if r == 0:
                ax.set_title(f"{lab}", fontsize=11.5, weight="bold")
            if r == 2:
                ax.set_xlabel("$e_x$ Error (cm)", fontsize=10.5)
            if c == 0:
                ax.set_ylabel(f"{disp_title}\n$e_y$ Error (cm)", fontsize=10.5, weight="bold")
            ax.grid(True, ls="--", alpha=.4)
            ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_p2p_scatter.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_p2p_scatter.png'}")


def fig_contour_unrolled(data):
    """Contour (Cross-track) error along the path vs arc length s."""
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 10.5), dpi=220)
    for r, (tn, rec) in enumerate(data.items()):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        for c, (lab, _, col) in enumerate(METHODS):
            ax = axes[r, c]
            m = rec[lab]
            ax.scatter(m["s"], m["d"], s=6, c=col, alpha=0.45, linewidths=0, label="Cross-track error")
            ax.axhline(0, c="k", lw=1.2)
            ax.axhspan(-10, 10, color="green", alpha=0.08, label="±10 cm bound")
            ax.set_ylim(-45, 45)
            if r == 0:
                ax.set_title(f"{lab}", fontsize=11.5, weight="bold")
            if r == 2:
                ax.set_xlabel("Arc Length $s$ Along Path (m)", fontsize=10.5)
            if c == 0:
                ax.set_ylabel(f"{disp_title}\nCross-track Error $d$ (cm)", fontsize=10, weight="bold")
            ax.grid(True, ls="--", alpha=.4)
            ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_contour_unrolled.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_contour_unrolled.png'}")


def _hist_row(axs, data, key, xlab, signed, row_idx):
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]][row_idx]
    metric_name = "P2P Error" if not signed else "Signed Contour Error"
    for idx, (ax, (tn, rec)) in enumerate(zip(axs, data.items())):
        disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
        allv = np.concatenate([rec[l][key] for l, _, _ in METHODS])
        lo, hi = (np.percentile(allv, 0.5), np.percentile(allv, 99.5)) if signed else (0, np.percentile(allv, 99))
        bins = np.linspace(lo, hi, 40)
        for lab, _, col in METHODS:
            v = rec[lab][key]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.18, color=col)
            ax.hist(v, bins=bins, density=True, histtype="step", color=col, lw=1.6, label=lab)
        if signed:
            ax.axvline(0, c="k", lw=1)
        ax.set_title(f"{sub_tags[idx]} {metric_name}: {disp_title}", weight="bold", fontsize=11)
        ax.set_xlabel(xlab, fontsize=10)
        ax.set_ylabel("Probability Density", fontsize=10)
        ax.grid(True, ls="--", alpha=.4)
        ax.legend(fontsize=8)


def fig_hist(data):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 8.5), dpi=220)
    _hist_row(axes[0], data, "p2p", "P2P Euclidean Error $\|e\|_2$ (cm)", False, 0)
    _hist_row(axes[1], data, "d", "Signed Contour Error $d$ (cm)", True, 1)
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_hist_p2p_contour.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_hist_p2p_contour.png'}")


def fig_cdf(data):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 8.5), dpi=250)
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]
    for row, (key, ttl) in enumerate([("p2p", "P2P Error"), ("d", "Contour Error")]):
        for idx, (ax, (tn, rec)) in enumerate(zip(axes[row], data.items())):
            disp_title = TRAJ_TITLES.get(tn, tn).split(" (")[0]
            xmax = 0
            for lab, _, col in METHODS:
                v = np.sort(np.abs(rec[lab][key]))
                cdf = np.arange(1, len(v) + 1) / len(v)
                is_our = "Ours" in lab
                ax.plot(v, cdf, color=col, lw=2.6 if is_our else 1.7, label=lab)
                xmax = max(xmax, np.percentile(v, 99))
            ax.axhline(.5, c="gray", ls="--", lw=.9)
            ax.axhline(.95, c="k", ls="--", lw=.9)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{sub_tags[row][idx]} {ttl} CDF: {disp_title}", weight="bold", fontsize=11)
            ax.set_xlabel(f"{ttl} (cm)", fontsize=10)
            if idx == 0:
                ax.set_ylabel("Cumulative Probability", fontsize=10.5, weight="bold")
            ax.grid(True, ls="--", alpha=.4)
            ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    for d in [OUT, PAPER_FIG]:
        fig.savefig(d / "fig_cdf_p2p_contour.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved: {OUT / 'fig_cdf_p2p_contour.png'} and {PAPER_FIG / 'fig_cdf_p2p_contour.png'}")


def summary(data):
    rows = []
    for tn, rec in data.items():
        for lab, _, _ in METHODS:
            m = rec[lab]
            a = np.abs(m["d"])
            rows.append(dict(Trajectory=tn, Method=lab,
                             P2P_MAE=m["p2p"].mean(), P2P_RMSE=np.sqrt((m["p2p"]**2).mean()),
                             P2P_CDF50=np.percentile(m["p2p"], 50), P2P_CDF95=np.percentile(m["p2p"], 95),
                             Contour_MAE=a.mean(), Contour_RMSE=np.sqrt((a**2).mean()),
                             Contour_CDF50=np.percentile(a, 50), Contour_CDF95=np.percentile(a, 95),
                             Contour_signed_bias=m["d"].mean()))
    df = pd.DataFrame(rows).round(2)
    df.to_csv(OUT / "metrics_p2p_contour_cm.csv", index=False)
    return df


if __name__ == "__main__":
    D = load()
    fig_trajectories_2d(D)
    fig_p2p_scatter(D)
    fig_contour_unrolled(D)
    fig_hist(D)
    fig_cdf(D)
    print(summary(D).to_string(index=False))

