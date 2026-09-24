"""
plot_cir_samples.py
===================
Vẽ CIR đầy đủ 1016 mẫu cho mỗi nhãn (LOS, Board, Glass).
Mỗi nhãn lấy 1 mẫu ngẫu nhiên, đánh dấu vị trí FP_IDX và cửa sổ 50 mẫu [FP-2 .. FP+47].
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SEED = 456

BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# File → (label_int, tên hiển thị, màu)
DATA_FILES = [
    ("LOS_315G2.csv",   0, "LOS",   "#2196F3"),   # xanh dương
    ("BOARD.csv",       1, "Board", "#F44336"),   # đỏ
    ("GLASS_315G2.csv", 2, "Glass", "#4CAF50"),   # xanh lá
]

CIR_COLS  = [f"CIR{i}" for i in range(1016)]
FP_PRE    = 2
FP_POST   = 48   # tổng cửa sổ = 50
N_CIR_WIN = FP_PRE + FP_POST


def load_random_sample(csv_path: Path, seed: int):
    """Đọc file, lấy 1 dòng ngẫu nhiên, trả về (cir_array, fp_idx, label_val)."""
    df = pd.read_csv(csv_path)
    row = df.sample(n=1, random_state=seed).iloc[0]
    cir = row[CIR_COLS].values.astype(float)
    fp  = int(row["FP_IDX"])

    label_val = None
    for cand in ["LABEL", "Label", "label"]:
        if cand in df.columns:
            label_val = row[cand]
            break
    return cir, fp, label_val


# ══════════════════════════════════════════════════════════════════════════════
# 1. Subplot 3 nhãn trên cùng 1 figure
# ══════════════════════════════════════════════════════════════════════════════
def plot_all_in_one():
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=False)
    fig.suptitle("CIR đầy đủ 1016 mẫu – 1 mẫu ngẫu nhiên mỗi nhãn", fontsize=14, fontweight="bold", y=1.01)

    for ax, (fname, label_int, display, color) in zip(axes, DATA_FILES):
        fpath = DATA_DIR / fname
        cir, fp, label_val = load_random_sample(fpath, SEED + label_int)

        x = np.arange(1016)

        # Vùng cửa sổ FP
        win_start = max(fp - FP_PRE, 0)
        win_end   = min(win_start + N_CIR_WIN, 1015)
        if win_end - win_start < N_CIR_WIN:
            win_start = win_end - N_CIR_WIN

        ax.fill_betweenx(
            [cir.min() * 1.05, cir.max() * 1.15],
            win_start, win_end,
            color=color, alpha=0.12, label=f"Cửa sổ FP [{win_start}..{win_end}]"
        )

        # Đường CIR
        ax.plot(x, cir, color=color, linewidth=0.8, alpha=0.85, label="CIR")

        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.set_title(f"Nhãn {label_int}: {display}{label_str}  –  file: {fname}", fontsize=11)
        ax.set_xlabel("Chỉ số CIR", fontsize=9)
        ax.set_ylabel("Biên độ CIR", fontsize=9)
        ax.set_xlim(-5, 1020)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    out = RESULT_DIR / "cir_all_labels.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Overlay 3 nhãn trên 1 trục (so sánh trực quan)
# ══════════════════════════════════════════════════════════════════════════════
def plot_overlay():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title("Overlay CIR 3 nhãn – 1 mẫu ngẫu nhiên mỗi nhãn", fontsize=13, fontweight="bold")

    for fname, label_int, display, color in DATA_FILES:
        fpath = DATA_DIR / fname
        cir, fp, label_val = load_random_sample(fpath, SEED + label_int)
        x = np.arange(1016)
        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.plot(x, cir, color=color, linewidth=0.8, alpha=0.75,
                label=f"{display}{label_str}  FP={fp}")

    ax.set_xlabel("Chỉ số CIR", fontsize=10)
    ax.set_ylabel("Biên độ CIR", fontsize=10)
    ax.set_xlim(-5, 1020)
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    out = RESULT_DIR / "cir_overlay.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Zoom vào cửa sổ 50 mẫu quanh FP
# ══════════════════════════════════════════════════════════════════════════════
def plot_fp_window_zoom():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    fig.suptitle(f"Zoom cửa sổ FP-{FP_PRE}..FP+{FP_POST-1} (50 mẫu) – mỗi nhãn", fontsize=13, fontweight="bold")

    for ax, (fname, label_int, display, color) in zip(axes, DATA_FILES):
        fpath = DATA_DIR / fname
        cir, fp, label_val = load_random_sample(fpath, SEED + label_int)

        win_start = max(fp - FP_PRE, 0)
        win_end   = min(win_start + N_CIR_WIN, 1015)
        if win_end - win_start < N_CIR_WIN:
            win_start = win_end - N_CIR_WIN

        x_win  = np.arange(win_start, win_end)
        cir_win = cir[win_start:win_end]

        ax.plot(x_win, cir_win, color=color, linewidth=1.4, marker="o",
                markersize=3, label="CIR window")

        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.set_title(f"{display}{label_str}", fontsize=11)
        ax.set_xlabel("Chỉ số CIR", fontsize=9)
        ax.set_ylabel("Biên độ", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    out = RESULT_DIR / "cir_fp_window_zoom.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    print("=" * 60)
    print("Vẽ CIR 1016 mẫu cho 3 nhãn (LOS / Board / Glass)")
    print("=" * 60)

    missing = [f for f, *_ in DATA_FILES if not (DATA_DIR / f).exists()]
    if missing:
        print(f"\n[LỖI] Không tìm thấy file: {missing}")
        print(f"Hãy chắc chắn thư mục Data/ nằm cùng cấp với script này.")
    else:
        plot_all_in_one()     # subplot 3 nhãn riêng lẻ
        plot_overlay()        # overlay 3 nhãn chồng lên nhau
        plot_fp_window_zoom() # zoom cửa sổ 50 mẫu quanh FP
        print("\nXong! 3 file ảnh đã lưu vào result/")
