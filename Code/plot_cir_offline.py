"""
plot_cir_offline.py
===================
Vẽ dạng sóng CIR cho từng trạng thái kênh truyền, lấy mẫu từ bộ dữ liệu ĐO TĨNH
(static) — tức các file dạng ``Data/**/*Static*.csv``.

Khác với bộ dữ liệu động (Tag di chuyển), bộ tĩnh được thu với Tag và Anchor
giữ nguyên vị trí, nên mỗi mẫu phản ánh đúng dạng sóng đặc trưng của vật cản.

Script tự dò mọi file khớp ``*Static*.csv`` trong ``Data/`` (quét cả các thư mục
con theo ngày đo), suy ra tên hiển thị từ tên file (``NLOS_Static_315G2.csv`` →
``NLOS``) và đọc nhãn thật trong cột LABEL. File chưa đo xong sẽ bị bỏ qua kèm
cảnh báo, nên có thể chạy lại bất cứ lúc nào khi bổ sung thêm dữ liệu.

HAI FORMAT CSV
--------------
Firmware CŨ in cả 1016 mẫu CIR → cửa sổ quanh FP phải CẮT RA khi vẽ, và hình
CIR đầy đủ 1016 mẫu vẽ được. Firmware MỚI chỉ in 50 mẫu quanh FP → file ĐÃ là
cửa sổ, không còn dữ liệu ngoài cửa sổ để vẽ.

Script tự nhận diện theo số cột CIR và vẽ được cả hai:
    - 1016 cột → hình CIR đầy đủ, kèm dải tô vị trí cửa sổ FP
    - 50 cột   → chỉ vẽ cửa sổ, đánh dấu vạch First Path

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

BASE_DIR   = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.name == "Code") else Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result" / "static"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

GLOB_PATTERN = "*Static*.csv"

# Hai format CSV cùng tồn tại — xem ``Code/split_io.py`` để biết lý do.
#   - firmware CŨ: đủ 1016 cột CIR → phải cắt cửa sổ theo FP_IDX
#   - firmware MỚI: chỉ 50 cột CIR, bản thân file ĐÃ là cửa sổ quanh FP
N_CIR_LEGACY    = 1016
CIR_COLS_LEGACY = [f"CIR{i}" for i in range(N_CIR_LEGACY)]
FP_PRE    = 2
FP_POST   = 48   # tổng cửa sổ = 50
N_CIR_WIN = FP_PRE + FP_POST
CIR_COLS_WIN = [f"CIR{i}" for i in range(N_CIR_WIN)]

# Khoá trạng thái (suy ra từ tên file) → (tên hiển thị, màu)
LABEL_STYLE = {
    "los":   ("LOS",   "#2196F3"),   # xanh dương
    "board": ("Board", "#F44336"),   # đỏ
    "glass": ("Glass", "#4CAF50"),   # xanh lá
    "nlos":  ("NLOS",  "#FF9800"),   # cam
    "table": ("Table", "#9C27B0"),   # tím
}
# Thứ tự hiển thị mong muốn; trạng thái lạ sẽ được xếp sau, theo alphabet
DISPLAY_ORDER = ["los", "board", "glass", "nlos", "table"]
FALLBACK_COLORS = ["#00BCD4", "#795548", "#607D8B", "#E91E63"]


# ══════════════════════════════════════════════════════════════════════════════
# Dò file static và suy ra tên trạng thái
# ══════════════════════════════════════════════════════════════════════════════
def state_key(csv_path: Path) -> str:
    """'NLOS_Static_315G2.csv' → 'nlos'; 'BOARD_Static.csv' → 'board'."""
    parts = [p for p in re.split(r"[_\-\s]+", csv_path.stem.lower()) if p]
    parts = [p for p in parts if p != "static" and not re.fullmatch(r"\d+g\d+", p)]
    return "_".join(parts) or csv_path.stem.lower()


def discover_static_files():
    """Trả về list[(state_key, csv_path)] đã sắp xếp theo DISPLAY_ORDER.

    Quét ĐỆ QUY trong ``Data/`` vì dữ liệu được tổ chức theo ngày đo
    (``Data/Day 1/``, ``Data/Day 2/``, …). Mỗi trạng thái chỉ lấy file ĐẦU TIÊN
    gặp được, để một trạng thái không lấn át các trạng thái khác trên hình.
    """
    found = {}
    for fpath in sorted(DATA_DIR.rglob(GLOB_PATTERN)):
        key = state_key(fpath)
        if key in found:
            print(f"  [!] Bỏ qua {fpath.relative_to(DATA_DIR)}: trùng trạng thái "
                  f"'{key}' (đã có {found[key].relative_to(DATA_DIR)})")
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


def cir_column_count(df) -> int:
    """Số cột CIR liên tục có trong df (``CIR0``, ``CIR1``, … cho tới khi đứt)."""
    n = 0
    while f"CIR{n}" in df.columns:
        n += 1
    return n


def load_random_sample(csv_path: Path, seed: int):
    """Đọc file, lấy 1 dòng ngẫu nhiên.

    Trả về ``(cir, fp_idx, label_val, n_rows, is_window)``. ``is_window=True``
    nghĩa là ``cir`` ĐÃ là cửa sổ 50 mẫu quanh FP (format mới, firmware chỉ gửi
    50 mẫu); ``False`` là chuỗi đầy đủ 1016 mẫu (format cũ).
    """
    keep = set(CIR_COLS_LEGACY) | {"FP_IDX", "LABEL", "Label", "label"}
    df = pd.read_csv(csv_path, usecols=lambda c: c in keep)

    n_cols = cir_column_count(df)
    if n_cols == N_CIR_WIN:
        is_window, cir_cols = True, CIR_COLS_WIN
    elif n_cols == N_CIR_LEGACY:
        is_window, cir_cols = False, CIR_COLS_LEGACY
    else:
        raise ValueError(
            f"{csv_path.name}: số cột CIR không nhận dạng được ({n_cols}); "
            f"cần {N_CIR_WIN} (format mới) hoặc {N_CIR_LEGACY} (format cũ)")

    if "FP_IDX" not in df.columns:
        raise KeyError(f"{csv_path.name}: thiếu cột FP_IDX")

    row = df.sample(n=1, random_state=seed).iloc[0]
    cir = row[cir_cols].values.astype(float)
    fp  = int(row["FP_IDX"])

    label_val = None
    for cand in ["LABEL", "Label", "label"]:
        if cand in df.columns:
            label_val = row[cand]
            break
    return cir, fp, label_val, len(df), is_window


def fp_window(fp: int):
    """Cửa sổ 50 mẫu [FP-2 .. FP+47], kẹp trong biên mảng CIR."""
    win_start = max(fp - FP_PRE, 0)
    win_end   = min(win_start + N_CIR_WIN, len(CIR_COLS_LEGACY) - 1)
    if win_end - win_start < N_CIR_WIN:
        win_start = win_end - N_CIR_WIN
    return win_start, win_end


def panel_series(cir, fp: int, is_window: bool, window_only: bool = False):
    """Dữ liệu (x, y) của một panel, trục x theo CHỈ SỐ CIR TUYỆT ĐỐI.

    ``window_only=True`` → chỉ 50 mẫu quanh FP. Với format cũ, ``window_only=
    False`` trả về toàn bộ 1016 mẫu; với format mới chỉ có 50 mẫu nên hai chế
    độ trùng nhau (không còn dữ liệu ngoài cửa sổ để vẽ).
    """
    if is_window:
        # File đã là cửa sổ: mẫu thứ 0 ứng với chỉ số FP - FP_PRE
        return np.arange(fp - FP_PRE, fp - FP_PRE + N_CIR_WIN), cir

    if not window_only:
        return np.arange(len(CIR_COLS_LEGACY)), cir

    win_start, win_end = fp_window(fp)
    return np.arange(win_start, win_end), cir[win_start:win_end]


def shared_limits(samples, window_only: bool = False, headroom: float = 1.15):
    """Giới hạn X/Y dùng chung cho mọi panel.

    Lấy theo trạng thái có dải biên độ lớn nhất, nhờ đó mọi panel cùng thang đo
    và so sánh được trực tiếp bằng mắt. ``headroom`` là hệ số chừa biên trên
    (đủ chỗ cho dải tô cửa sổ FP, vốn vẽ tới ``max * 1.15``).
    """
    series = [panel_series(cir, fp, is_win, window_only)
              for _, _, _, cir, fp, _, is_win in samples]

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

    for ax, (key, display, color, cir, fp, label_val, is_win) in zip(axes, samples):
        x, y = panel_series(cir, fp, is_win)
        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""

        ax.plot(x, y, color=color, linewidth=0.8, alpha=0.85, label="CIR")

        if is_win:
            # File chỉ chứa cửa sổ quanh FP → không còn phần sóng ngoài cửa sổ
            # để tô dải; đánh dấu First Path bằng vạch đứng.
            ax.axvline(fp, color=color, ls="--", lw=1.3, alpha=0.9,
                       label=f"First Path @ {fp}")
            title = (f"{display}{label_str}   —   FP_IDX={fp} "
                     f"(cửa sổ {N_CIR_WIN} mẫu)")
        else:
            win_start, win_end = fp_window(fp)
            ax.fill_betweenx(
                [cir.min() * 1.05, cir.max() * 1.15],
                win_start, win_end,
                color=color, alpha=0.12, label=f"Cửa sổ FP [{win_start}..{win_end}]"
            )
            title = f"{display}{label_str}   —   FP_IDX={fp}"

        ax.set_title(title, fontsize=11)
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

    for key, display, color, cir, fp, label_val, is_win in samples:
        x, y = panel_series(cir, fp, is_win)
        label_str = f" (LABEL={int(label_val)})" if label_val is not None else ""
        ax.plot(x, y, color=color, linewidth=0.8, alpha=0.75,
                label=f"{display}{label_str}  FP={fp}")
        if is_win:
            ax.axvline(fp, color=color, ls=":", lw=1.0, alpha=0.7)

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

    # Also save publication-ready English 2-panel figure for IEEE Paper (3 classes: LOS, Board, Table)
    paper_dir = BASE_DIR / "Paper" / "figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    fig_p, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.3), dpi=220,
                                     gridspec_kw={"width_ratios": [1.35, 1.0]})
    eng_names = {
        "los": "LOS (Direct Path)",
        "board": "Board NLOS",
        "table": "Table NLOS",
    }
    samples_3cls = [s for s in samples if s[0] in ("los", "board", "table")]
    for key, display, color, cir, fp, label_val, is_win in samples_3cls:
        x_full, y_full = panel_series(cir, fp, is_win, window_only=False)
        eng_lbl = eng_names.get(key, display)
        ax1.plot(x_full, y_full, color=color, linewidth=1.05, alpha=0.88,
                 label=f"{eng_lbl} (FP={fp})")
        x_win, y_win = panel_series(cir, fp, is_win, window_only=True)
        rel_idx = np.arange(-FP_PRE, len(y_win) - FP_PRE)
        ax2.plot(rel_idx, y_win, color=color, linewidth=1.7, marker="o",
                 markersize=3.0, alpha=0.92, label=f"{eng_lbl}")

    ax1.axvspan(738, 798, color="#90CAF9", alpha=0.20, label="First-Path Window")
    ax1.set_title("(a) Full 1016-Tap DW1000 CIR Accumulator Profile", fontsize=11, weight="bold")
    ax1.set_xlabel("Absolute Accumulator Tap Index", fontsize=10)
    ax1.set_ylabel("CIR Magnitude", fontsize=10)
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_lo, y_hi)
    ax1.legend(fontsize=8.8, loc="upper right", framealpha=0.92)
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    ax2.axvline(0, color="black", linestyle="--", linewidth=1.3, alpha=0.8, label="Detected FP Index (0)")
    ax2.set_title("(b) Extracted 50-Tap Window [FP-2, FP+47]", fontsize=11, weight="bold")
    ax2.set_xlabel("Relative Tap Offset from First Path (FP_IDX)", fontsize=10)
    ax2.set_ylabel("CIR Magnitude", fontsize=10)
    ax2.set_xlim(-FP_PRE - 0.5, N_CIR_WIN - FP_PRE - 0.5)
    ax2.set_ylim(y_lo, y_hi)
    ax2.legend(fontsize=8.8, loc="upper right", framealpha=0.92)
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    fig_p.tight_layout()
    paper_out = paper_dir / "cir_overlay.png"
    fig_p.savefig(paper_out, dpi=220, bbox_inches="tight")
    plt.close(fig_p)
    print(f"Saved English IEEE CIR figure (3 classes): {paper_out}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Zoom vào cửa sổ 50 mẫu quanh FP
# ══════════════════════════════════════════════════════════════════════════════
def plot_fp_window_zoom(samples):
    n = len(samples)
    (x_lo, x_hi), (y_lo, y_hi) = shared_limits(samples, window_only=True, headroom=1.08)

    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4), sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]

    for ax, (key, display, color, cir, fp, label_val, is_win) in zip(axes, samples):
        x_win, cir_win = panel_series(cir, fp, is_win, window_only=True)

        ax.plot(x_win, cir_win, color=color, linewidth=1.4, marker="o",
                markersize=3, label=f"FP={fp}")
        # Với cả hai format, First Path luôn nằm tại chỉ số tuyệt đối `fp`
        ax.axvline(fp, color=color, ls="--", lw=1.2, alpha=0.85)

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
    print("Vẽ dạng sóng CIR — bộ dữ liệu ĐO TĨNH (static)")
    print("=" * 64)

    files = discover_static_files()

    if not files:
        print(f"\n[LỖI] Không tìm thấy file nào khớp Data/**/{GLOB_PATTERN}")
        print("Hãy đặt các file đo tĩnh vào thư mục Data/ (VD: Data/Day 1/NLOS_Static_315G2.csv).")
        raise SystemExit(1)

    samples = []
    for idx, (key, fpath) in enumerate(files):
        display, color = style_for(key, idx)
        cir, fp, label_val, n_rows, is_win = load_random_sample(fpath, SEED + idx)
        samples.append((key, display, color, cir, fp, label_val, is_win))
        label_str = f"{int(label_val)}" if label_val is not None else "?"
        fmt = f"cửa sổ {N_CIR_WIN}" if is_win else f"đủ {N_CIR_LEGACY}"
        print(f"  [{display:<6}] {str(fpath.relative_to(DATA_DIR)):<32} {n_rows:>6,} mẫu | "
              f"LABEL={label_str} | FP_IDX={fp} | {fmt}")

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
