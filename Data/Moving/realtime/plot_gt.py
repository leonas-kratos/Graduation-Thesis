#!/usr/bin/env python3
"""
plot_gt_only.py
===============
Vẽ ground truth (nét đứt đen) từ setup.txt lên background vector 315G2.
Không cần CSV, không tính RMSE.

Cách dùng:
    python3 plot_gt_only.py                        # vẽ tất cả quỹ đạo trong setup.txt
    python3 plot_gt_only.py --traj straight        # chỉ vẽ một quỹ đạo cụ thể
    python3 plot_gt_only.py --traj square rectangle
"""

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ─── Background Map config (giống plot_trajectories_comparison.py) ───────────
PDF_BG_NAME   = "315G2.drawio.pdf"
BG_CACHE_SVG  = HERE / "315G2.svg"
BG_EXTENT_M   = [-1.2500, 11.6264, -1.0500, 6.9008]
SVG_WIDTH_PT  = 3427.9199
SVG_HEIGHT_PT = 2117.04


def get_svg():
    if not BG_CACHE_SVG.exists():
        pdf = HERE / PDF_BG_NAME
        if pdf.exists():
            subprocess.run(["pdftocairo", "-svg", str(pdf), str(BG_CACHE_SVG)], check=True)
        else:
            raise SystemExit(f"❌ Không tìm thấy {PDF_BG_NAME} trong {HERE}")
    return BG_CACHE_SVG.read_text(encoding="utf-8")


def to_svg(x_mm, y_mm):
    W = BG_EXTENT_M[1] - BG_EXTENT_M[0]
    H = BG_EXTENT_M[3] - BG_EXTENT_M[2]
    xs = (x_mm / 1000.0 - BG_EXTENT_M[0]) * (SVG_WIDTH_PT  / W)
    ys = (BG_EXTENT_M[3] - y_mm / 1000.0) * (SVG_HEIGHT_PT / H)
    return xs, ys


# ─── Parse setup.txt ─────────────────────────────────────────────────────────
def parse_setup(path):
    anchors, trajs = {}, {}
    num = r"(-?[\d.]+)"
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # anchor: 0x1001: 0, 0
        m = re.match(rf"(0x[0-9a-fA-F]+)\s*:\s*{num}\s*,\s*{num}", line)
        if m:
            anchors[m.group(1).lower()] = (float(m.group(2)), float(m.group(3)))
            continue
        # square/rectangle: W x H, start in x0,y0  (kiểm tra trước để ưu tiên)
        m = re.match(rf"(\w+)\s*:.*?{num}\s*x\s*{num}\s*,\s*start in\s*{num}\s*,\s*{num}", line)
        if m:
            w, h, x0, y0 = (float(m.group(i)) for i in range(2, 6))
            trajs[m.group(1)] = np.array([
                [x0, y0], [x0+w, y0], [x0+w, y0+h], [x0, y0+h], [x0, y0]
            ])
            continue
        # polygon nhiều điểm: p0 -> p1 -> p2 -> ... (board_rectangle, v.v.)
        all_pts = re.findall(rf"{num}\s*,\s*{num}", line.split(":", 1)[1] if ":" in line else "")
        if len(all_pts) > 2:
            name = re.match(r"(\w+)\s*:", line).group(1)
            trajs[name] = np.array([[float(x), float(y)] for x, y in all_pts])
            continue
        # straight: x0,y0 -> x1,y1
        m = re.match(rf"(\w+)\s*:\s*{num}\s*,\s*{num}\s*->\s*{num}\s*,\s*{num}", line)
        if m:
            trajs[m.group(1)] = np.array([[float(m.group(2)), float(m.group(3))],
                                           [float(m.group(4)), float(m.group(5))]])
    return anchors, trajs


# ─── Build SVG overlay ───────────────────────────────────────────────────────
def build_overlay(pts, anchors):
    lines = ['<g id="gt_layer" font-family="-apple-system, sans-serif">']

    svg_pts = [to_svg(p[0], p[1]) for p in pts]
    d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in svg_pts)
    lines.append(
        f'<path d="{d}" stroke="#000000" stroke-width="8" '
        f'stroke-dasharray="28,16" fill="none" stroke-linecap="round"/>'
    )

    # Anchors
    for aid, (ax, ay) in anchors.items():
        sx, sy = to_svg(ax, ay)
        lines.append(
            f'<rect x="{sx-18:.2f}" y="{sy-18:.2f}" width="36" height="36" '
            f'fill="#dc2626" stroke="#000000" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{sx+24:.2f}" y="{sy+10:.2f}" fill="#dc2626" '
            f'font-size="34px" font-weight="bold">{aid}</text>'
        )

    lines.append('</g>')
    return "\n".join(lines)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Vẽ GT nét đứt đen lên background 315G2")
    ap.add_argument("--setup", default=str(HERE / "setup.txt"))
    ap.add_argument("--traj", nargs="*", help="Tên quỹ đạo muốn vẽ (mặc định: tất cả)")
    ap.add_argument("--out", default=str(HERE / "gt_only"), help="Thư mục output")
    args = ap.parse_args()

    anchors, all_trajs = parse_setup(args.setup)
    if not all_trajs:
        raise SystemExit("❌ Không tìm thấy quỹ đạo nào trong setup.txt")

    # Lọc quỹ đạo cần vẽ
    if args.traj:
        missing = [t for t in args.traj if t not in all_trajs]
        if missing:
            raise SystemExit(f"❌ Không tìm thấy quỹ đạo: {missing}. Có: {list(all_trajs)}")
        trajs_to_draw = {k: all_trajs[k] for k in args.traj}
    else:
        trajs_to_draw = all_trajs

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    svg_base = get_svg()

    for name, pts in trajs_to_draw.items():
        overlay = build_overlay(pts, anchors)
        merged  = svg_base[:svg_base.rfind("</svg>")] + overlay + "\n</svg>"

        tmp_svg = out_dir / f"gt_{name}.svg"
        pdf_out = out_dir / f"gt_{name}.pdf"
        png_out = out_dir / f"gt_{name}.png"

        tmp_svg.write_text(merged, encoding="utf-8")

        # Xuất PDF vector
        try:
            subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_out), str(tmp_svg)], check=True)
            print(f"📄 PDF vector: {pdf_out}")
        except Exception as e:
            print(f"⚠️ rsvg-convert PDF lỗi: {e}")

        # Xuất PNG 2800px
        try:
            subprocess.run(["rsvg-convert", "-f", "png", "-w", "2800", "-o", str(png_out), str(tmp_svg)], check=True)
            tmp_svg.unlink(missing_ok=True)
            print(f"🖼️  PNG: {png_out}")
        except Exception as e:
            print(f"⚠️ rsvg-convert PNG lỗi: {e}")
            print(f"📝 SVG giữ lại tại: {tmp_svg}")


if __name__ == "__main__":
    main()
