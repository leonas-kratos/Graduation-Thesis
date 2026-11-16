#!/usr/bin/env python3
"""
plot_trajectories_comparison.py
===============================
Đánh giá các file CSV realtime (ekf_realtime_*.csv, fgo_ekf_realtime_*.csv,
cnn_ekf_*.csv, lse_*.csv ...) chạy trên Pi so với quỹ đạo chuẩn trong setup.txt.

- Đọc anchor + quỹ đạo (straight / square / rectangle / human) từ setup.txt.
- Mỗi file CSV: tự tìm các cặp cột X_<NAME>_mm / Y_<NAME>_mm (vd. FGOEKF, EKF, LSE).
- Sai số = khoảng cách vuông góc từ điểm ước lượng tới đường quỹ đạo chuẩn
  (cross-track error, không cần đồng bộ thời gian).
- Tự chọn quỹ đạo khớp nhất (RMSE nhỏ nhất) hoặc chỉ định bằng --traj.
- Xuất bảng metrics (RMSE, Mean, Median, P95, Max) ra CSV + ảnh quỹ đạo PNG.

Cách dùng:
    python3 plot_trajectories_comparison.py                 # tất cả *.csv realtime trong thư mục
    python3 plot_trajectories_comparison.py a.csv b.csv     # chỉ định file
    python3 plot_trajectories_comparison.py --traj rectangle
"""

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = {"LSE": "#b0b0b0", "EKF": "#ff7f0e", "CNNEKF": "#1f77b4",
          "FGOEKF": "#2ca02c", "CNNFGO": "#9467bd",
          "SFMCCUKF": "#d62728", "SFUKF": "#17becf", "MCCUKF": "#e377c2",
          "GUKF": "#8c564b", "SFKF": "#bcbd22"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Đọc setup.txt: anchor + quỹ đạo chuẩn
# ─────────────────────────────────────────────────────────────────────────────
def parse_setup(path):
    anchors, trajs = {}, {}
    num = r"(-?[\d.]+)"
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(rf"(0x[0-9a-fA-F]+)\s*:\s*{num}\s*,\s*{num}", line)
        if m:
            anchors[m.group(1).lower()] = (float(m.group(2)), float(m.group(3)))
            continue
        m = re.match(rf"(\w+)\s*:\s*{num}\s*,\s*{num}\s*->\s*{num}\s*,\s*{num}", line)
        if m:  # straight: x0, y0 -> x1, y1
            trajs[m.group(1)] = np.array([[float(m.group(2)), float(m.group(3))],
                                          [float(m.group(4)), float(m.group(5))]])
            continue
        m = re.match(rf"(\w+)\s*:.*?{num}\s*x\s*{num}\s*,\s*start in\s*{num}\s*,\s*{num}", line)
        if m:  # hình chữ nhật W x H bắt đầu tại (x0, y0), đi +X rồi +Y, khép kín
            w, h, x0, y0 = (float(m.group(i)) for i in range(2, 6))
            trajs[m.group(1)] = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h],
                                          [x0, y0 + h], [x0, y0]])
    return anchors, trajs


# ─────────────────────────────────────────────────────────────────────────────
# 2. Sai số khoảng cách điểm -> polyline
# ─────────────────────────────────────────────────────────────────────────────
def dist_to_polyline(pts, poly):
    best = np.full(len(pts), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(1e-9, ab @ ab), 0.0, 1.0)
        proj = a + t[:, None] * ab
        best = np.minimum(best, np.linalg.norm(pts - proj, axis=1))
    return best


def stats(err_mm):
    e = err_mm / 10.0  # cm
    return {"RMSE_cm": np.sqrt(np.mean(e ** 2)), "Mean_cm": e.mean(),
            "Median_cm": np.median(e), "P95_cm": np.percentile(e, 95),
            "Max_cm": e.max(), "N": len(e)}


def load_estimates(csv_path, skip_sec):
    df = pd.read_csv(csv_path, low_memory=False)
    if "elapsed_sec" in df.columns:
        df = df[df["elapsed_sec"] > skip_sec]
    ests = {}
    for c in df.columns:
        m = re.match(r"X_(\w+?)_mm$", c)
        if m and f"Y_{m.group(1)}_mm" in df.columns:
            xy = df[[c, f"Y_{m.group(1)}_mm"]].apply(pd.to_numeric, errors="coerce").dropna().values
            if len(xy):
                ests[m.group(1)] = xy
    return ests


# ─────────────────────────────────────────────────────────────────────────────
# 3. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Đánh giá CSV realtime so với quỹ đạo chuẩn setup.txt")
    ap.add_argument("csv", nargs="*", help="File CSV (mặc định: *_realtime_*.csv trong thư mục)")
    ap.add_argument("--setup", default=str(HERE / "setup.txt"))
    ap.add_argument("--traj", default="realtime", help="Tên quỹ đạo trong setup.txt (mặc định: realtime 8700x3180; auto = tự chọn)")
    ap.add_argument("--skip-sec", type=float, default=1.0, help="Bỏ qua N giây đầu (warmup)")
    ap.add_argument("--out", default=str(HERE / "evaluation_results"))
    args = ap.parse_args()

    anchors, trajs = parse_setup(args.setup)
    if not trajs:
        raise SystemExit("❌ Không tìm thấy quỹ đạo trong setup.txt")
    files = args.csv or sorted(set(
        glob.glob(str(HERE / "*realtime*.csv")) +
        glob.glob(str(HERE / "*_ekf_*.csv")) +
        glob.glob(str(HERE / "lse_*.csv")) +
        glob.glob(str(HERE / "result_*.csv"))   # output từ realtime_mcc.py
    ))
    files = [f for f in files if "sim_test" not in f]
    if not files:
        raise SystemExit("❌ Không có file CSV nào để đánh giá")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for f in files:
        ests = load_estimates(f, args.skip_sec)
        if not ests:
            print(f"⚠️ Bỏ qua {f}: không có cột X_*_mm/Y_*_mm")
            continue
        # Chọn quỹ đạo: theo --traj hoặc RMSE nhỏ nhất của thuật toán chính (không phải LSE)
        main_key = next((k for k in ests if k != "LSE"), "LSE")
        if args.traj and args.traj != "auto":
            traj_name = args.traj
        else:
            traj_name = min(trajs, key=lambda t: np.sqrt(np.mean(dist_to_polyline(ests[main_key], trajs[t]) ** 2)))
        gt = trajs[traj_name]

        print("=" * 78)
        print(f"📄 {Path(f).name}  |  Quỹ đạo chuẩn: {traj_name}")
        print(f"{'Thuật toán':<10} {'N':>7} {'RMSE':>8} {'Mean':>8} {'Median':>8} {'P95':>8} {'Max':>8}  (cm)")
        for k, xy in ests.items():
            s = stats(dist_to_polyline(xy, gt))
            print(f"{k:<10} {s['N']:>7d} {s['RMSE_cm']:>8.1f} {s['Mean_cm']:>8.1f} "
                  f"{s['Median_cm']:>8.1f} {s['P95_cm']:>8.1f} {s['Max_cm']:>8.1f}")
            rows.append({"file": Path(f).name, "trajectory": traj_name, "algorithm": k,
                         **{kk: round(v, 2) if isinstance(v, float) else v for kk, v in s.items()}})

        # Vẽ quỹ đạo
        fig, ax = plt.subplots(figsize=(11, 7), dpi=150)
        ax.plot(gt[:, 0] / 1000, gt[:, 1] / 1000, "k--", lw=2.5, label=f"Ground Truth ({traj_name})", zorder=10)
        ax.plot(gt[0, 0] / 1000, gt[0, 1] / 1000, "o", color="crimson", ms=9, zorder=12)
        for k, xy in ests.items():
            s = stats(dist_to_polyline(xy, gt))
            lab = f"{k} (RMSE {s['RMSE_cm']:.1f} cm)"
            if k == "LSE":
                ax.scatter(xy[::6, 0] / 1000, xy[::6, 1] / 1000, s=3, color=COLORS["LSE"], alpha=0.4, label=lab, zorder=1)
            else:
                ax.plot(xy[:, 0] / 1000, xy[:, 1] / 1000, lw=1.8, color=COLORS.get(k), label=lab, zorder=3)
        for aid, (x, y) in anchors.items():
            ax.scatter(x / 1000, y / 1000, marker="s", s=100, color="crimson", edgecolor="black", zorder=15)
            ax.annotate(aid, (x / 1000, y / 1000), textcoords="offset points", xytext=(6, 6), fontsize=8, weight="bold")
        ax.set_aspect("equal")
        ax.grid(True, ls=":", alpha=0.6)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(f"{Path(f).name} — {traj_name}", weight="bold")
        ax.legend(loc="best", fontsize=8.5)
        png = out_dir / f"{Path(f).stem}_trajectory.png"
        fig.tight_layout()
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        print(f"🖼️  {png}")

    if rows:
        summary = out_dir / "evaluation_summary.csv"
        pd.DataFrame(rows).to_csv(summary, index=False)
        print("=" * 78)
        print(f"📊 Bảng tổng hợp: {summary}")


if __name__ == "__main__":
    main()
