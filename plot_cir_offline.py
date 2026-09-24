"""
plot_cir_offline.py
===================
Vẽ CIR đầy đủ 1016 mẫu cho từng trạng thái kênh truyền, lấy mẫu từ bộ dữ liệu
ĐO TĨNH (static) — tức các file dạng ``Data/*Static*.csv``.

Khác với bộ dữ liệu động (Tag di chuyển), bộ tĩnh được thu với Tag và Anchor
giữ nguyên vị trí, nên mỗi mẫu phản ánh đúng dạng sóng đặc trưng của vật cản.

Script tự dò mọi file khớp ``Data/*Static*.csv``, suy ra tên hiển thị từ tên
file (``NLOS_Static_315G2.csv`` → ``NLOS``) và đọc nhãn thật trong cột LABEL.
File chưa đo xong sẽ bị bỏ qua kèm cảnh báo, nên có thể chạy lại bất cứ lúc nào
khi bổ sung thêm dữ liệu.

Kết quả: 3 ảnh trong ``result/static/``
    1. cir_all_labels.png     — mỗi trạng thái một subplot riêng
    2. cir_overlay.png        — chồng tất cả trạng thái lên một trục
    3. cir_fp_window_zoom.png — zoom cửa sổ 50 mẫu quanh FP_IDX

Mỗi hình vẽ MỘT mẫu ngẫu nhiên (theo ``SEED``) của từng trạng thái, không phải
trung bình — nhờ vậy thấy được dạng sóng thực tế của một phép đo đơn lẻ.

Ngoài ra script in và lưu ``result/static/distance_stats.csv``: trung bình,
phương sai và độ lệch chuẩn của cột ``range`` (cự ly phần cứng trả về, mm) trên
toàn bộ mẫu của từng trạng thái.

Cả ba ảnh dùng chung một thang đo: giới hạn trục X và trục Y được lấy theo
trạng thái có dải biên độ lớn nhất, nên mọi panel quan sát và so sánh được
trực tiếp với nhau.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 456

BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result" / "static"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

GLOB_PATTERN = "*Static*.csv"

CIR_COLS  = [f"CIR{i}" for i in range(1016)]
FP_PRE    = 2
FP_POST   = 48   # tổng cửa sổ = 50
N_CIR_WIN = FP_PRE + FP_POST

# Khoá trạng thái (suy ra từ tên file) → (tên hiển thị, màu)
LABEL_STYLE = {
    "los":   ("LOS",   "#2196F3"),   # xanh dương
    "board": ("Board", "#F44336"),   # đỏ
    "glass": ("Glass", "#4CAF50"),   # xanh lá
    "nlos":  ("NLOS",  "#FF9800"),   # cam
}
# Thứ tự hiển thị mong muốn; trạng thái lạ sẽ được xếp sau, theo alphabet
DISPLAY_ORDER = ["los", "board", "glass", "nlos"]
FALLBACK_COLORS = ["#9C27B0", "#00BCD4", "#795548", "#607D8B"]


# ══════════════════════════════════════════════════════════════════════════════
# Dò file static và suy ra tên trạng thái
# ══════════════════════════════════════════════════════════════════════════════
def state_key(csv_path: Path) -> str:
    """'NLOS_Static_315G2.csv' → 'nlos'; 'BOARD_Static.csv' → 'board'."""
    parts = [p for p in re.split(r"[_\-\s]+", csv_path.stem.lower()) if p]
    parts = [p for p in parts if p != "static" and not re.fullmatch(r"\d+g\d+", p)]
    return "_".join(parts) or csv_path.stem.lower()


def discover_static_files():
    """Trả về list[(state_key, csv_path)] đã sắp xếp theo DISPLAY_ORDER."""
    found = {}
    for fpath in sorted(DATA_DIR.glob(GLOB_PATTERN)):
        key = state_key(fpath)
        if key in found:
            print(f"  [!] Bỏ qua {fpath.name}: trùng trạng thái '{key}' "
                  f"(đã có {found[key].name})")
            continue
        found[key] = fpath

    def sort_key(item):
        key = item[0]
        return (DISPLAY_ORDER.index(key), "") if key in DISPLAY_ORDER else (len(DISPLAY_ORDER), key)

    return sorted(found.items(), key=sort_key)


def style_for(key: str, idx: int):
    """Tên hiển thị + màu cho một trạng thái."""
    if key in LABEL_STYLE:
        return LABEL_STYLE[key]
    return key.upper(), FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]


def load_random_sample(csv_path: Path, seed: int):
    """Đọc file, lấy 1 dòng ngẫu nhiên, trả về (cir_array, fp_idx, label_val)."""
    keep = set(CIR_COLS) | {"FP_IDX", "LABEL", "Label", "label"}
    df = pd.read_csv(csv_path, usecols=lambda c: c in keep)

    row = df.sample(n=1, random_state=seed).iloc[0]
    cir = row[CIR_COLS].values.astype(float)
    fp  = int(row["FP_IDX"])

    label_val = None
    for cand in ["LABEL", "Label", "label"]:
        if cand in df.columns:
            label_val = row[cand]
            break
    return cir, fp, label_val, len(df)


def fp_window(fp: int):
    """Cửa sổ 50 mẫu [FP-2 .. FP+47], kẹp trong biên mảng CIR."""
    win_start = max(fp - FP_PRE, 0)
    win_end   = min(win_start + N_CIR_WIN, len(CIR_COLS) - 1)
    if win_end - win_start < N_CIR_WIN:
        win_start = win_end - N_CIR_WIN
    return win_start, win_end


def panel_series(cir, fp: int, window_only: bool = False):
    """Dữ liệu (x, y) của một panel.

    window_only=True → chỉ 50 mẫu quanh FP; ngược lại → toàn bộ 1016 mẫu.
    """
    if not window_only:
        return np.arange(len(CIR_COLS)), cir
    win_start, win_end = fp_window(fp)
    return np.arange(win_start, win_end), cir[win_start:win_end]


def shared_limits(samples, window_only: bool = False, headroom: float = 1.15):
    """Giới hạn X/Y dùng chung cho mọi panel.

    Lấy theo trạng thái có dải biên độ lớn nhất, nhờ đó mọi panel cùng thang đo
    và so sánh được trực tiếp bằng mắt. ``headroom`` là hệ số chừa biên trên
    (đủ chỗ cho dải tô cửa sổ FP, vốn vẽ tới ``max * 1.15``).
    """
    series = [panel_series(cir, fp, window_only) for _, _, _, cir, fp, _ in samples]

    x_lo = min(float(x.min()) for x, _ in series)
    x_hi = max(float(x.max()) for x, _ in series)
    y_lo = min(float(y.min()) for _, y in series)
    y_hi = max(float(y.max()) for _, y in series)

    pad_x = max(1.0, 0.005 * (x_hi - x_lo))
    y_bot = 0.0 if y_lo >= 0 else y_lo * 1.05

    return (x_lo - pad_x, x_hi + pad_x), (y_bot, y_hi * headroom)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Subplot mỗi trạng thái một panel
# ══════════════════════════════════════════════════════════════════════════════
def plot_all_in_one(samples):
    n = len(samples)
    (x_lo, x_hi), (y_lo, y_hi) = shared_limits(samples)

    fig, axes = plt.subplots(n, 1, figsize=(14, 3.6 * n), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[:, 0]

    for ax, (key, display, color, cir, fp, label_val) in zip(axes, samples):
        x, y = panel_series(cir, fp)
        win_start, win_end = fp_window(fp)

        ax.fill_betweenx(
            [cir.min() * 1.05, cir.max() * 1.15],
            win_start, win_end,
            color=color, alpha=0.12, label=f"Cửa sổ FP [{win_start}..{win_end}]"
        )
        ax.plot(x, y, color=color, linewidth=0.8, alpha=0.85, label="CIR")

        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.set_title(f"{display}{label_str}   —   FP_IDX={fp}", fontsize=11)
        ax.set_ylabel("Biên độ CIR", fontsize=9)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, linewidth=0.4, alpha=0.5)

    axes[-1].set_xlabel("Chỉ số CIR", fontsize=9)

    plt.tight_layout()
    out = RESULT_DIR / "cir_all_labels.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Overlay tất cả trạng thái trên 1 trục (so sánh trực quan)
# ══════════════════════════════════════════════════════════════════════════════
def plot_overlay(samples):
    # Dùng đúng thang đo của hình subplot để hai hình đọc được với nhau
    (x_lo, x_hi), (y_lo, y_hi) = shared_limits(samples)

    fig, ax = plt.subplots(figsize=(14, 5))

    for key, display, color, cir, fp, label_val in samples:
        x, y = panel_series(cir, fp)
        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.plot(x, y, color=color, linewidth=0.8, alpha=0.75,
                label=f"{display}{label_str}  FP={fp}")

    ax.set_xlabel("Chỉ số CIR", fontsize=10)
    ax.set_ylabel("Biên độ CIR", fontsize=10)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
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
def plot_fp_window_zoom(samples):
    n = len(samples)
    (x_lo, x_hi), (y_lo, y_hi) = shared_limits(samples, window_only=True, headroom=1.08)

    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]

    for ax, (key, display, color, cir, fp, label_val) in zip(axes, samples):
        x_win, cir_win = panel_series(cir, fp, window_only=True)

        ax.plot(x_win, cir_win, color=color, linewidth=1.4, marker="o",
                markersize=3, label=f"FP={fp}")

        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.set_title(f"{display}{label_str}", fontsize=11)
        ax.set_xlabel("Chỉ số CIR", fontsize=9)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.legend(fontsize=8)
        ax.grid(True, linewidth=0.4, alpha=0.5)

    axes[0].set_ylabel("Biên độ", fontsize=9)

    plt.tight_layout()
    out = RESULT_DIR / "cir_fp_window_zoom.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. Thống kê cự ly phần cứng trả về (cột range)
# ══════════════════════════════════════════════════════════════════════════════
def compute_distance_stats(files):
    """Thống kê cột ``range`` (cự ly phần cứng trả về, đơn vị mm) theo trạng thái.

    Tính trên TOÀN BỘ mẫu của file, không phải mẫu ngẫu nhiên đã vẽ. Phương sai
    và độ lệch chuẩn dùng bậc tự do ``ddof=1`` (ước lượng không chệch từ mẫu).
    """
    rows = []
    for idx, (key, fpath) in enumerate(files):
        display, _ = style_for(key, idx)
        df = pd.read_csv(fpath, usecols=lambda c: c in {"range", "LABEL"})
        if "range" not in df.columns:
            print(f"  [!] {fpath.name} không có cột 'range' — bỏ qua thống kê cự ly")
            continue

        r = df["range"].to_numpy(dtype=float)
        rows.append({
            "Trạng thái":         display,
            "File":               fpath.name,
            "Số mẫu":             len(r),
            "Cự ly TB (mm)":      r.mean(),
            "Phương sai (mm²)":   r.var(ddof=1),
            "Độ lệch chuẩn (mm)": r.std(ddof=1),
        })
    return rows


def report_distance_stats(rows):
    """In bảng thống kê cự ly ra terminal và lưu thành CSV."""
    if not rows:
        return

    df = pd.DataFrame(rows)
    print("\nThống kê cự ly phần cứng trả về (cột 'range', đơn vị mm):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    out = RESULT_DIR / "distance_stats.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu: {out}")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 64)
    print("Vẽ CIR 1016 mẫu — bộ dữ liệu ĐO TĨNH (static)")
    print("=" * 64)

    files = discover_static_files()

    if not files:
        print(f"\n[LỖI] Không tìm thấy file nào khớp Data/{GLOB_PATTERN}")
        print("Hãy đặt các file đo tĩnh vào thư mục Data/ (VD: NLOS_Static_315G2.csv).")
        raise SystemExit(1)

    samples = []
    for idx, (key, fpath) in enumerate(files):
        display, color = style_for(key, idx)
        cir, fp, label_val, n_rows = load_random_sample(fpath, SEED + idx)
        samples.append((key, display, color, cir, fp, label_val))
        label_str = f"{int(label_val)}" if label_val is not None else "?"
        print(f"  [{display:<6}] {fpath.name:<28} {n_rows:>6,} mẫu | "
              f"LABEL={label_str} | FP_IDX={fp}")

    missing = [k.upper() for k in DISPLAY_ORDER if k not in dict(files)]
    if missing:
        print(f"\n  [!] Chưa có dữ liệu static cho: {', '.join(missing)}")
        print("      Chạy lại script sau khi đo xong để hình được cập nhật đầy đủ.")

    print()
    plot_all_in_one(samples)      # subplot từng trạng thái
    plot_overlay(samples)         # overlay tất cả trạng thái
    plot_fp_window_zoom(samples)  # zoom cửa sổ 50 mẫu quanh FP
    print(f"\nXong! 3 file ảnh đã lưu vào {RESULT_DIR.relative_to(BASE_DIR)}/")

    # Thống kê cự ly: đọc lại toàn bộ cột range, không chỉ mẫu đã vẽ
    report_distance_stats(compute_distance_stats(files))
