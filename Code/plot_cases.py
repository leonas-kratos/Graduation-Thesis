"""
plot_cases.py
=============
Lấy ngẫu nhiên các mẫu đại diện cho 4 trường hợp (0: LOS, 1: Board, 2: Glass, 3: Wall)
từ tập dữ liệu (Static, Moving hoặc Combined) và vẽ đồ thị đáp ứng xung kênh truyền (50 CIR).

Tạo ra 2 biểu đồ:
1. cir_4_cases_grid.png   : Lưới 2x2 thể hiện chi tiết từng trường hợp kèm đỉnh cực đại (Peak).
2. cir_4_cases_overlay.png: Vẽ chồng 4 trường hợp trên cùng một đồ thị để so sánh hình thái xung.
"""

import argparse
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result"

CLASS_INFO = {
    0: {"name": "LOS (Line-of-Sight)", "color": "#1f77b4", "anchor": "0x1001"},
    1: {"name": "NLOS - Board (Ván gỗ)", "color": "#2ca02c", "anchor": "0x1002"},
    2: {"name": "NLOS - Glass (Kính)", "color": "#ff7f0e", "anchor": "0x1003"},
    3: {"name": "NLOS - Wall (Tường)", "color": "#d62728", "anchor": "0x1004"},
}

N_CIR = 50


def load_dataset(mode="combined"):
    """
    Đọc dữ liệu theo chế độ: static, moving hoặc combined (mix & shuffle).
    """
    cir_cols = [f"CIR{i}" for i in range(N_CIR)]
    static_path = DATA_DIR / "static315G2.csv"
    moving_path = DATA_DIR / "moving315G2.csv"

    if mode == "static":
        df = pd.read_csv(static_path)
    elif mode == "moving":
        df = pd.read_csv(moving_path)
    else:  # combined
        df_s = pd.read_csv(static_path)
        df_m = pd.read_csv(moving_path)
        df = pd.concat([df_s, df_m], ignore_index=True)

    # Đảm bảo có đủ 50 cột CIR và cột Label
    if not all(c in df.columns for c in cir_cols):
        # Fallback nếu tên f9..f58
        f_cols = [f"f{i}" for i in range(9, 9 + N_CIR)]
        if all(c in df.columns for c in f_cols):
            rename_map = {f"f{i}": f"CIR{i - 9}" for i in range(9, 9 + N_CIR)}
            df = df.rename(columns=rename_map)

    if "Label" not in df.columns and "actual_range" in df.columns:
        df = df.rename(columns={"actual_range": "Label"})

    return df


def sample_cases(df, seed=None):
    """
    Chọn ngẫu nhiên 1 mẫu đại diện cho mỗi trường hợp (0, 1, 2, 3).
    """
    cir_cols = [f"CIR{i}" for i in range(N_CIR)]
    samples = {}

    rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

    for label in sorted(CLASS_INFO.keys()):
        df_label = df[df["Label"] == label]
        if len(df_label) == 0:
            continue
        idx = rng.choice(df_label.index)
        row = df_label.loc[idx]
        cir_values = row[cir_cols].values.astype(np.float32)
        samples[label] = {
            "index": idx,
            "anchor_id": row.get("anchor_id", CLASS_INFO[label]["anchor"]),
            "range": row.get("range", "N/A"),
            "cir": cir_values,
        }

    return samples


def plot_grid(samples, out_path, mode_title="Combined"):
    """
    Vẽ lưới 2x2 cho 4 trường hợp.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    axes = axes.flatten()

    x_axis = np.arange(N_CIR)

    for label, ax in enumerate(axes):
        info = CLASS_INFO[label]
        sample = samples[label]
        cir = sample["cir"]
        peak_idx = int(np.argmax(cir))
        peak_val = cir[peak_idx]

        ax.plot(
            x_axis, cir, color=info["color"], linewidth=2.2,
            marker="o", markersize=3, label=f"Mẫu #{sample['index']}"
        )
        ax.fill_between(x_axis, 0, cir, color=info["color"], alpha=0.15)

        # Đánh dấu đỉnh cực đại
        ax.scatter([peak_idx], [peak_val], color="black", s=50, zorder=5)
        ax.annotate(
            f"Peak: CIR{peak_idx} = {peak_val:.0f}",
            xy=(peak_idx, peak_val),
            xytext=(peak_idx + 2, peak_val * 0.92 if peak_val > 3000 else peak_val + 500),
            arrowprops=dict(facecolor="black", shrink=0.08, width=1, headwidth=6),
            fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.6)
        )

        title = (
            f"Trường hợp {label}: {info['name']}\n"
            f"[Anchor: {sample['anchor_id']} | Range: {sample['range']} mm | Peak: CIR{peak_idx}={peak_val:.0f}]"
        )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Biên độ CIR (Amplitude)", fontsize=10)
        ax.set_xlabel("Chỉ số mẫu CIR (0 -> 49)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    plt.suptitle(
        f"Dạng sóng đáp ứng xung kênh truyền 50 CIR - 4 trường hợp ({mode_title} Dataset)",
        fontsize=14, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ lưới 2x2 vào: {out_path}")


def plot_overlay(samples, out_path, mode_title="Combined"):
    """
    Vẽ chồng cả 4 trường hợp trên cùng một đồ thị để so sánh trực quan.
    """
    fig, ax = plt.subplots(figsize=(12, 6.5))
    x_axis = np.arange(N_CIR)

    for label in sorted(CLASS_INFO.keys()):
        info = CLASS_INFO[label]
        sample = samples[label]
        cir = sample["cir"]
        peak_idx = int(np.argmax(cir))
        peak_val = cir[peak_idx]

        ax.plot(
            x_axis, cir,
            color=info["color"],
            linewidth=2.2,
            marker="o",
            markersize=3,
            label=f"Nhãn {label} - {info['name']} (Peak: CIR{peak_idx}={peak_val:.0f})"
        )

    ax.set_title(
        f"So sánh dạng sóng 50 CIR giữa 4 trường hợp ({mode_title} Dataset)",
        fontsize=13, fontweight="bold", pad=12
    )
    ax.set_xlabel("Chỉ số mẫu CIR (0 -> 49)", fontsize=11)
    ax.set_ylabel("Biên độ CIR (Amplitude)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ so sánh chồng vào: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Lấy ngẫu nhiên 4 mẫu và vẽ đồ thị 50 CIR cho 4 trường hợp")
    parser.add_argument("--dataset", type=str, default="combined", choices=["combined", "static", "moving"],
                        help="Bộ dữ liệu sử dụng: combined (mặc định), static, hoặc moving")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed để tái lập kết quả (để trống nếu muốn lấy ngẫu nhiên mỗi lần chạy)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Thư mục lưu ảnh kết quả (mặc định: result/<dataset>/)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (RESULT_DIR / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"LẤY MẪU VÀ VẼ ĐỒ THỊ 4 TRƯỜNG HỢP (DATASET: {args.dataset.upper()})")
    print("=" * 80)

    # 1. Đọc dữ liệu
    df = load_dataset(mode=args.dataset)
    print(f"Tổng số mẫu trong dữ liệu: {len(df):,} dòng")

    # 2. Lấy 4 mẫu ngẫu nhiên cho 4 trường hợp
    samples = sample_cases(df, seed=args.seed)

    print("\nThông tin 4 mẫu đã chọn:")
    print("-" * 80)
    for label, s in samples.items():
        cir = s["cir"]
        peak_idx = int(np.argmax(cir))
        peak_val = cir[peak_idx]
        name = CLASS_INFO[label]["name"]
        print(f"  * Trường hợp {label} ({name:<25}): Index #{s['index']:<6} | Anchor: {s['anchor_id']} | Range: {s['range']} mm | Peak tại CIR{peak_idx} = {peak_val:.0f}")
    print("-" * 80)

    # 3. Vẽ biểu đồ
    grid_path = out_dir / "cir_4_cases_grid.png"
    overlay_path = out_dir / "cir_4_cases_overlay.png"

    plot_grid(samples, grid_path, mode_title=args.dataset.capitalize())
    plot_overlay(samples, overlay_path, mode_title=args.dataset.capitalize())

    print("\nHoàn tất! Biểu đồ đã sẵn sàng.")


if __name__ == "__main__":
    main()
