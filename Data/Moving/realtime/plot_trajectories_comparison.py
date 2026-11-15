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
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
COLORS = {"LSE": "#b0b0b0", "EKF": "#ff7f0e", "CNNEKF": "#1f77b4",
          "FGOEKF": "#2ca02c", "CNNFGO": "#9467bd"}

# Tên hiển thị: key = tên cột CSV, value = nhãn in ra
# CNNEKF_CONST được gán động trong main() dựa vào tên file
DISPLAY_NAMES = {
    "LSE":         "CNN LSE",
    "EKF":         "EKF",
    "CNNEKF":      "CNN-EKF (adaptive R)",
    "CNNEKFCONST": "CNN-EKF (const R)",
    "FGOEKF":      "FGO-EKF",
    "CNNFGO":      "CNN-FGO",
}

# ─────────────────────────────────────────────────────────────────────────────
# Cấu hình Background Map (315G2.drawio.pdf)
# ─────────────────────────────────────────────────────────────────────────────
PDF_BG_NAME = "315G2.drawio.pdf"
BG_CACHE_SVG = HERE / "315G2.svg"

# Thông số căn chỉnh (khớp 100% với cấu hình web alignment)
# X_offset: -900.0 mm, Y_offset: -1050.0 mm
# Extent chuẩn mét:
#BG_EXTENT_M = [-0.900, 11.4765, -1.050, 6.5921]
BG_EXTENT_M = [-1.2500, 11.6264, -1.0500, 6.9008]
SVG_WIDTH_PT = 3427.9199
SVG_HEIGHT_PT = 2117.04


def get_base_svg_content():
    """Lấy nội dung SVG vector nguyên gốc từ file PDF 315G2."""
    if not BG_CACHE_SVG.exists():
        pdf_path = HERE / PDF_BG_NAME
        if pdf_path.exists():
            try:
                subprocess.run(["pdftocairo", "-svg", str(pdf_path), str(BG_CACHE_SVG)], check=True)
            except Exception as e:
                print(f"⚠️ Lỗi convert PDF sang SVG: {e}")
                return None
    if BG_CACHE_SVG.exists():
        return BG_CACHE_SVG.read_text(encoding="utf-8")
    return None


def export_vector_pdf(svg_base, gt, ests, anchors, traj_name, stats_dict, pdf_out_path):
    """
    Tạo trực tiếp file PDF 100% Vector nguyên gốc:
    Ghép thẳng các nét quỹ đạo, Ground Truth và Anchor UWB vào bản vẽ vector 315G2.
    Độ sắc nét, tương phản tuyệt đối khi zoom và in ấn.
    """
    W_m = BG_EXTENT_M[1] - BG_EXTENT_M[0]
    H_m = BG_EXTENT_M[3] - BG_EXTENT_M[2]
    scale_x = SVG_WIDTH_PT / W_m
    scale_y = SVG_HEIGHT_PT / H_m

    def to_svg(xm, ym):
        xs = (xm - BG_EXTENT_M[0]) * scale_x
        ys = (BG_EXTENT_M[3] - ym) * scale_y
        return xs, ys

    overlay = ['<g id="trajectory_vector_layer" font-family="-apple-system, sans-serif">']

    # 1. Ground Truth (nét đứt đen)
    pts_gt = [to_svg(p[0] / 1000.0, p[1] / 1000.0) for p in gt]
    d_gt = 'M ' + ' L '.join(f'{x:.2f},{y:.2f}' for x, y in pts_gt)
    overlay.append(f'<path d="{d_gt}" stroke="#000000" stroke-width="7" stroke-dasharray="24,14" fill="none" />')

    # 2. LSE (chấm tròn) — bắt tất cả key có "LSE" trong tên
    for k, xy in ests.items():
        if "LSE" not in k:
            continue
        c = COLORS.get(k, "#b0b0b0")
        for p in xy[::5]:
            x, y = to_svg(p[0] / 1000.0, p[1] / 1000.0)
            overlay.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{c}" opacity="0.45" />')

    # 3. Các thuật toán chính (line)
    for k, xy in ests.items():
        if "LSE" in k:
            continue
        c = COLORS.get(k, "#1f77b4")
        pts_k = [to_svg(p[0] / 1000.0, p[1] / 1000.0) for p in xy]
        d_k = 'M ' + ' L '.join(f'{x:.2f},{y:.2f}' for x, y in pts_k)
        overlay.append(f'<path d="{d_k}" stroke="{c}" stroke-width="6.5" fill="none" />')

    # 4. Anchors UWB
    for aid, (ax, ay) in anchors.items():
        sx, sy = to_svg(ax / 1000.0, ay / 1000.0)
        overlay.append(f'<rect x="{sx-18:.2f}" y="{sy-18:.2f}" width="36" height="36" fill="#dc2626" stroke="#000000" stroke-width="3" />')
        overlay.append(f'<text x="{sx+24:.2f}" y="{sy+10:.2f}" fill="#dc2626" font-size="36px" font-weight="bold">{aid}</text>')

    # 5. Legend Top Middle
    legend_items = [f'Ground Truth ({traj_name})']
    for k in ests:
        if k in stats_dict:
            label = DISPLAY_NAMES.get(k, k)
            legend_items.append(f'{label} (RMSE {stats_dict[k]["RMSE_cm"]:.1f} cm)')

    # Legend động: GT → LSE trước → EKF sau
    legend_entries = []
    legend_entries.append(("gt", "#000000", "Ground Truth"))
    for k in sorted(ests, key=lambda x: (0 if "LSE" in x else 1)):
        c = COLORS.get(k, "#1f77b4")
        label = DISPLAY_NAMES.get(k, k)
        legend_entries.append(("lse" if "LSE" in k else "line", c, label))

    item_w = 480
    total_w = item_w * len(legend_entries) + 80
    legend_svg = [f'<g transform="translate(400, 70)">',
                  f'<rect x="0" y="0" width="{total_w}" height="85" rx="10" fill="#ffffff" opacity="0.94" stroke="#bbbbbb" stroke-width="2" />']
    x_cur = 40
    for kind, color, label in legend_entries:
        if kind == "gt":
            legend_svg.append(f'<line x1="{x_cur}" y1="42" x2="{x_cur+70}" y2="42" stroke="{color}" stroke-width="6" stroke-dasharray="16,10" />')
            legend_svg.append(f'<text x="{x_cur+85}" y="52" font-size="28px" fill="{color}">{label}</text>')
        elif kind == "lse":
            legend_svg.append(f'<circle cx="{x_cur+10}" cy="42" r="8" fill="{color}" />')
            legend_svg.append(f'<text x="{x_cur+30}" y="52" font-size="28px" fill="{color}">{label}</text>')
        else:
            legend_svg.append(f'<line x1="{x_cur}" y1="42" x2="{x_cur+70}" y2="42" stroke="{color}" stroke-width="6" />')
            legend_svg.append(f'<text x="{x_cur+85}" y="52" font-size="28px" fill="{color}" font-weight="bold">{label}</text>')
        x_cur += item_w
    legend_svg.append('</g>')
    overlay.append('\n'.join(legend_svg))

    overlay.append('</g>')

    idx = svg_base.rfind('</svg>')
    merged_svg = svg_base[:idx] + '\n'.join(overlay) + '\n</svg>'

    tmp_svg = pdf_out_path.with_suffix('.tmp.svg')
    tmp_svg.write_text(merged_svg, encoding='utf-8')
    try:
        subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(pdf_out_path), str(tmp_svg)], check=True)
    except Exception as e:
        print(f"⚠️ Lỗi convert SVG -> PDF: {e}")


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
    files = args.csv or sorted(set(glob.glob(str(HERE / "*realtime*.csv")) +
                                   glob.glob(str(HERE / "*_ekf_*.csv")) +
                                   glob.glob(str(HERE / "lse_*.csv"))))
    files = [f for f in files if "sim_test" not in f]
    if not files:
        raise SystemExit("❌ Không có file CSV nào để đánh giá")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    svg_base = get_base_svg_content()

    for f in files:
        ests = load_estimates(f, args.skip_sec)
        if not ests:
            print(f"⚠️ Bỏ qua {f}: không có cột X_*_mm/Y_*_mm")
            continue

        # Đổi tên key CNNEKF theo tên file: ekfconst → CNNEKFCONST, còn lại giữ CNNEKF
        is_const = "ekfconst" in Path(f).name.lower()
        if "CNNEKF" in ests and is_const:
            ests["CNNEKFCONST"] = ests.pop("CNNEKF")

        # Chọn quỹ đạo: theo --traj hoặc RMSE nhỏ nhất của thuật toán chính (không phải LSE)
        main_key = next((k for k in ests if k != "LSE"), "LSE")
        if args.traj and args.traj != "auto":
            traj_name = args.traj
        else:
            traj_name = min(trajs, key=lambda t: np.sqrt(np.mean(dist_to_polyline(ests[main_key], trajs[t]) ** 2)))
        gt = trajs[traj_name]

        print("=" * 78)
        print(f"📄 {Path(f).name}  |  Quỹ đạo chuẩn: {traj_name}")
        print(f"{'Thuật toán':<24} {'N':>7} {'RMSE':>8} {'Mean':>8} {'Median':>8} {'P95':>8} {'Max':>8}  (cm)")
        stats_by_algo = {}
        for k, xy in ests.items():
            s = stats(dist_to_polyline(xy, gt))
            stats_by_algo[k] = s
            label = DISPLAY_NAMES.get(k, k)
            print(f"{label:<24} {s['N']:>7d} {s['RMSE_cm']:>8.1f} {s['Mean_cm']:>8.1f} "
                  f"{s['Median_cm']:>8.1f} {s['P95_cm']:>8.1f} {s['Max_cm']:>8.1f}")
            rows.append({"file": Path(f).name, "trajectory": traj_name, "algorithm": label,
                         **{kk: round(v, 2) if isinstance(v, float) else v for kk, v in s.items()}})

        pdf_out = out_dir / f"{Path(f).stem}_trajectory.pdf"
        png_out = out_dir / f"{Path(f).stem}_trajectory.png"

        # 1. Xuất file PDF 100% Vector nguyên gốc từ PDF 315G2 (Cực kỳ sắc nét, tương phản tối đa)
        if svg_base is not None:
            export_vector_pdf(svg_base, gt, ests, anchors, traj_name, stats_by_algo, pdf_out)
            # Tạo PNG tương ứng từ SVG vector siêu nét qua rsvg-convert (nhanh và giữ độ nét chuẩn)
            tmp_svg = pdf_out.with_suffix('.tmp.svg')
            if tmp_svg.exists():
                subprocess.run(["rsvg-convert", "-f", "png", "-w", "2800", "-o", str(png_out), str(tmp_svg)], check=True)
                tmp_svg.unlink(missing_ok=True)
            print(f"📄 Vector PDF (Nét 100% nguyên bản): {pdf_out}")
            print(f"🖼️  PNG: {png_out}")
        else:
            print("⚠️ Không tìm thấy bản vẽ 315G2.drawio.pdf để ghép vector.")

    if rows:
        summary = out_dir / "evaluation_summary.csv"
        pd.DataFrame(rows).to_csv(summary, index=False)
        print("=" * 78)
        print(f"📊 Bảng tổng hợp: {summary}")


if __name__ == "__main__":
    main()
