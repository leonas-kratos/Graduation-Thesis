# -*- coding: utf-8 -*-
"""
error_analysis.py  --  Position Error Analysis (doc file KET QUA .csv cua realtime_mcc.py)
=======================================================================
Moi file result_<ALGO>.csv (do realtime_mcc.py ghi) co header:
    timestamp,elapsed_sec,X_<TAG>_mm,Y_<TAG>_mm,robot_v,robot_deg,anchor_id,range_raw_3d
Script CHI doc cot X_<TAG>_mm / Y_<TAG>_mm cua thuat toan chinh (bo qua cot LSE phu).
Moi dong la mot phep do anchor, giu ca cac diem lien tiep trung toa do.
Ho tro ca log .txt cua mcc_offline.py neu khong co CSV.

Usage:
    python error_analysis.py                      # result_LSE.csv, result_SF-KF.csv, ...
    python error_analysis.py --data_folder DIR    # DIR/result_<ALGO>1.csv .. result_<ALGO>5.csv
"""

import csv
import math
import re
import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.spatial import cKDTree

# ──────────────────────────────────────────────────────────────────────
# CONFIG (Toàn bộ dùng hệ đơn vị mm)
# ──────────────────────────────────────────────────────────────────────
RUNS = [
    ("result_LSE.csv",       "LSE",       "#FF9800"),
    ("result_SF-KF.csv",     "SF-KF",     "#E91E63"),
    ("result_SF-UKF.csv",    "SF-UKF",    "#009688"),
    ("result_MCCUKF.csv",    "MCC-UKF",   "#795548"),
    ("result_SF-MCCUKF.csv", "SF-MCC-UKF","#9C27B0"),
    ("result_GUKF.csv",      "GUKF",      "#3F51B5"),
]

# Waypoints (mm) — A → B → C → D → A
WAYPOINTS = np.array([[800.0, 400.0], [3200.0, 400.0], [3200.0, 8000.0], [800.0, 8000.0], [800.0, 400.0]], dtype=float)

ANCHORS = np.array([[0.0, 0.0], [0.0, 8800.0], [4000.0, 8800.0], [4000.0, 0.0]], dtype=float)

SEPARATE_TRAJECTORY_PLOTS = True   # False = 1 chung PNG, True = 5 PNG riêng
SPEED          = 650.0  # mm/s — tốc độ dùng để dựng ground truth
GT_SPACING     = 5.0    # mm   — khoảng cách giữa 2 điểm ground truth liên tiếp
OUTLIER_THRESH = 300.0  # mm   — ngưỡng coi là "outlier" cho outlier-rate %

# ──────────────────────────────────────────────────────────────────────
# 1. PARSE FILE
# ──────────────────────────────────────────────────────────────────────
_COL_X = re.compile(r'^X_(\w+?)_mm$')


def resolve_result_file(filepath):
    if os.path.exists(filepath):
        return filepath
    stem, _ = os.path.splitext(filepath)
    return stem + '.txt'


def parse_log_folder(base_fp: str, label: str, folder: str) -> tuple:
    """Doc DIR/result_<algo>1.csv .. 5.csv. Tra ve (pos_xy_gop, [pos_xy tung file])."""
    base, ext = os.path.splitext(os.path.basename(base_fp))
    per_file = []
    for i in range(1, 6):
        fp_i = resolve_result_file(os.path.join(folder, f"{base}{i}{ext}"))
        if not os.path.exists(fp_i):
            print(f"[SKIP] '{fp_i}' không tồn tại → bỏ qua run {i} của '{label}'")
            continue
        try:
            per_file.append(parse_log(fp_i))
        except Exception as e:
            print(f"[SKIP] '{fp_i}' LỖI: {e}")
    if not per_file:
        return None, []
    return np.concatenate(per_file, axis=0), per_file


def parse_log(filepath: str) -> np.ndarray:
    """Doc CSV cua realtime_mcc.py -> array (N, 2) [x, y] mm cua thuat toan chinh."""
    # Offline writes one log line per measurement; realtime writes named CSV columns.
    with open(filepath, encoding='utf-8-sig') as f:
        first = f.readline()
    if first.lstrip().startswith('['):
        points = []
        pattern = re.compile(r'x=([-+0-9.eE]+)\s+y=([-+0-9.eE]+)')
        with open(filepath, encoding='utf-8-sig') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    xy = [float(value) for value in match.groups()]
                    if all(math.isfinite(value) for value in xy):
                        points.append(xy)
        if not points:
            raise ValueError(f"Không đọc được điểm hợp lệ nào từ '{filepath}'")
        return np.array(points)
    with open(filepath, 'r', newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"'{filepath}' rỗng")
        header = [h.strip() for h in header]
        tags = []
        for i, h in enumerate(header):
            m = _COL_X.match(h)
            if m:
                tags.append((i, m.group(1)))
        main = [tg for tg in tags if tg[1].upper() != 'LSE'] or tags   # bo LSE phu, tru khi algo chinh la LSE
        if not main:
            raise ValueError(f"Không có cột X_<TAG>_mm trong '{filepath}': {header}")
        ix, tag = main[0]
        ycol = f"Y_{tag}_mm"
        if ycol not in header:
            raise ValueError(f"Thiếu cột {ycol} trong '{filepath}'")
        iy = header.index(ycol)

        data = []
        for row in reader:
            try:
                x = float(row[ix]); y = float(row[iy])
            except (ValueError, IndexError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            data.append([x, y])
    if not data:
        raise ValueError(f"Không đọc được điểm hợp lệ nào từ '{filepath}'")
    return np.array(data)


# ──────────────────────────────────────────────────────────────────────
# 2. GROUND TRUTH
# ──────────────────────────────────────────────────────────────────────
def build_ground_truth(waypoints: np.ndarray, speed: float,
                       spacing: float = GT_SPACING) -> tuple:
    """Tạo ground truth với khoảng cách bước `spacing` (mm)."""
    segs       = np.diff(waypoints, axis=0)
    seg_len    = np.linalg.norm(segs, axis=1)
    total_dist = seg_len.sum()
    n_points   = max(int(total_dist / spacing), 2)
    cum_dist   = np.concatenate([[0], np.cumsum(seg_len)])
    query_dist = np.linspace(0, total_dist, n_points)

    gt = np.zeros((n_points, 2))
    for i, d in enumerate(query_dist):
        idx  = np.clip(np.searchsorted(cum_dist, d, 'right') - 1,
                        0, len(segs) - 1)
        frac = (d - cum_dist[idx]) / (seg_len[idx] + 1e-9)
        gt[i] = waypoints[idx] + frac * segs[idx]
    return gt, total_dist / speed


# ──────────────────────────────────────────────────────────────────────
# 3. ERROR (KD-Tree)
# ──────────────────────────────────────────────────────────────────────
def compute_nearest_gt(pos_xy: np.ndarray, gt_xy: np.ndarray) -> tuple:
    tree         = cKDTree(gt_xy)
    errors, idx  = tree.query(pos_xy)
    nn_pts       = gt_xy[idx]
    err_vecs     = pos_xy - nn_pts
    return errors, nn_pts, err_vecs, idx

def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors ** 2)))


# ──────────────────────────────────────────────────────────────────────
# 3b. NHÃN CẠNH
# ──────────────────────────────────────────────────────────────────────
EDGE_NAMES = ["AB", "BC", "CD", "DA"]

def label_edges(waypoints: np.ndarray, gt_xy: np.ndarray) -> np.ndarray:
    segs       = np.diff(waypoints, axis=0)
    seg_len    = np.linalg.norm(segs, axis=1)
    total_dist = seg_len.sum()
    cum_dist   = np.concatenate([[0], np.cumsum(seg_len)])
    n_points   = len(gt_xy)
    query_dist = np.linspace(0, total_dist, n_points)
    seg_idx    = np.clip(np.searchsorted(cum_dist, query_dist, 'right') - 1,
                         0, len(segs) - 1)
    return seg_idx

def edge_breakdown(run_results: list, gt_edge_idx: np.ndarray) -> list:
    out = []
    for r in run_results:
        edge_labels = gt_edge_idx[r['gt_idx']]
        per_edge = {}
        for e in range(4):
            mask = edge_labels == e
            if mask.sum() == 0:
                per_edge[EDGE_NAMES[e]] = None
                continue
            err_e = r['errors'][mask]
            per_edge[EDGE_NAMES[e]] = {
                'n'      : int(mask.sum()),
                'rmse'   : rmse(err_e),
                'outlier_rate': float(np.mean(err_e > OUTLIER_THRESH)) * 100,
            }
        out.append({'label': r['label'], 'color': r['color'], 'per_edge': per_edge})
    return out


# ──────────────────────────────────────────────────────────────────────
# 4. BẢNG THỐNG KÊ
# ──────────────────────────────────────────────────────────────────────
def print_stability_table(run_results: list):
    header = (f"  {'Algorithm':<14}  {'RMSE':>10}  {'P50':>7}  "
              f"{'P95':>7}  {'Max':>7}  {'Std':>7}  "
              f"{'Bias':>7}")
    sep = "  " + "-" * (len(header) - 2)
    print(f"\n{'='*len(header)}")
    print(header)
    print(sep)

    for r in run_results:
        ev   = r['err_vecs']
        p50  = np.percentile(r['errors'], 50)
        p95  = np.percentile(r['errors'], 95)
        mx   = r['errors'].max()
        std_e= np.std(r['errors'])  # Độ lệch chuẩn tổng thể của sai số
        
        bx   = np.mean(ev[:, 0])
        by   = np.mean(ev[:, 1])
        bias = np.sqrt(bx**2 + by**2)
        
        print(
            f"  {r['label']:<14}  "
            f"{r['rmse_val']:>8.3f} mm  "
            f"{p50:>5.1f} mm  "
            f"{p95:>5.1f} mm  "
            f"{mx:>5.1f} mm  "
            f"{std_e:>5.1f} mm  "
            f"{bias:>5.1f} mm"
        )
        if r.get('rmse_mean_per_file') is not None:
            print(f"  {'':<14}  (RMSE trung bình cộng của 5 file riêng lẻ: "
                  f"{r['rmse_mean_per_file']:.3f} mm)")

    print(f"{'='*len(header)}")
    print("\n  Ghi chú:")
    print("    Đơn vị          = Milimet (mm)")
    print("    RMSE            = sqrt(mean(e²))    — sai số tổng thể")
    print("    P50/P95         = percentile 50%/95%")
    print("    Std             = std(e)            — độ lệch chuẩn của sai số khoảng cách")
    print("    Bias            = |mean(error_vec)| — systematic offset so với path\n")


def print_edge_table(edge_results: list):
    print(f"\n{'='*82}")
    print("  PHÂN TÍCH THEO CẠNH (RMSE & outlier-rate, "
          f"ngưỡng outlier = {OUTLIER_THRESH:.0f} mm)")
    print(f"{'='*82}")
    header = f"  {'Algorithm':<14}" + "".join(f"{e:>16}" for e in EDGE_NAMES)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for er in edge_results:
        row = f"  {er['label']:<14}"
        for e in EDGE_NAMES:
            pe = er['per_edge'][e]
            if pe is None:
                row += f"{'(no data)':>16}"
            else:
                row += f"{pe['rmse']:>8.3f}mm/{pe['outlier_rate']:>4.0f}%"
        print(row)
    print(f"{'='*82}")
    print("  Mỗi ô: RMSE(mm) / outlier-rate(%)  — outlier-rate = % điểm có "
          f"sai số > {OUTLIER_THRESH:.0f} mm trên cạnh đó.\n")


# ──────────────────────────────────────────────────────────────────────
# 5b. PLOT BOX PLOT
# ──────────────────────────────────────────────────────────────────────
def plot_boxplot_overall(run_results: list, folder_mode: bool, save_path: str = "box_mcc.png"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    # Chuyển đổi dữ liệu từ mm sang m
    data   = [r['errors'] / 1000.0 for r in run_results] 
    labels = [r['label'] for r in run_results]
    colors = [r['color'] for r in run_results]

    bp = ax.boxplot(data, patch_artist=True,
                    showfliers=True, whis=(5, 95),
                    flierprops=dict(marker='o', markersize=3.5,
                                    alpha=0.35, markeredgecolor='none'))
                                    
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(1.8)

    # Đổi nhãn sang mét
    ax.set_ylabel("Position Error (m)", fontsize=20, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=20)
    
    # Scale boxplot dựa trên chế độ LOS/NLOS
    if folder_mode:
        ax.set_ylim(0, 0.4)  # LOS
    else:
        ax.set_ylim(0, 1.5)  # NLOS
    
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"[✓] Box plot (overall) → {save_path}")
    plt.show()
    
def plot_boxplot_by_edge(run_results: list, gt_edge_idx: np.ndarray,
                         save_path: str = "ekf_box_by_edge.png"):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), sharey=True)

    for e, ax in enumerate(axes):
        data, labels, colors = [], [], []
        for r in run_results:
            edge_labels = gt_edge_idx[r['gt_idx']]
            mask = edge_labels == e
            if mask.sum() == 0:
                continue
            data.append(r['errors'][mask] / 1000.0)   # Dữ liệu mm -> m
            labels.append(r['label'])
            colors.append(r['color'])

        if not data:
            ax.set_visible(False)
            continue

        bp = ax.boxplot(data, patch_artist=True,
                        showfliers=True, whis=(5, 95),
                        flierprops=dict(marker='o', markersize=3.5,
                                        alpha=0.35, markeredgecolor='none'))
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(1.6)

        # Ẩn title, phóng to số trên trục
        ax.tick_params(axis='x', rotation=30, labelsize=14)
        ax.tick_params(axis='y', labelsize=14)
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)

    # Phóng to nhãn trục, ẩn suptitle
    axes[0].set_ylabel("Position Error (m)", fontsize=16, fontweight='bold')
    
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"[✓] Box plot (by edge) → {save_path}")
    plt.show()

# ──────────────────────────────────────────────────────────────────────
# 5. PLOT CDF
# ──────────────────────────────────────────────────────────────────────
def plot_cdf(run_results: list, save_path: str = "cdf_mcc.png"):
    fig, ax = plt.subplots(figsize=(10, 5))

    for r in run_results:
        # Chuyển đổi dữ liệu từ mm sang m
        sorted_e_m = np.sort(r['errors']) / 1000.0  
        cdf        = np.arange(1, len(sorted_e_m) + 1) / len(sorted_e_m)
        rmse_m     = r['rmse_val'] / 1000.0
        
        ax.plot(sorted_e_m, cdf, linewidth=2, color=r['color'],
                label=f"{r['label']}  (RMSE={rmse_m:.3f} m)")
        ax.axvline(rmse_m, color=r['color'],
                   linestyle='--', linewidth=1.0, alpha=0.6)

    # Đổi nhãn sang mét
    ax.set_xlabel("Position Error (m)", fontsize=18, fontweight='bold')
    ax.set_ylabel("CDF", fontsize=20, fontweight='bold')
    
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    
    ax.set_ylim(0, 1.02)
    # Scale CDF X-axis về 1.5m
    ax.set_xlim(0, 2.0) 
    
    ax.grid(True, linestyle='--', alpha=0.4)
    
    # Phóng to Legend lên 20 và đặt ra giữa phải
    ax.legend(fontsize=20, loc='center right')
            
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"[✓] CDF → {save_path}")
    plt.show()

# ──────────────────────────────────────────────────────────────────────
# 6. PLOT TRAJECTORY 2D
# ──────────────────────────────────────────────────────────────────────
def _draw_anchors(ax):
    ax.scatter(ANCHORS[:, 0], ANCHORS[:, 1], marker='o', s=140,
               color='red', edgecolors='black', linewidths=1.0,
               zorder=25, label="Anchors")
    for i, pt in enumerate(ANCHORS):
        ax.annotate(f"A{i+1}", pt, textcoords="offset points",
                    xytext=(8, -4), fontsize=12, fontweight='bold',
                    color='darkred')


def _set_axes_with_margin(ax, gt_xy, margin_ratio=0.25, min_margin=400.0):
    """Mở rộng xlim/ylim để bao trọn cả ground truth lẫn anchors, chừa margin."""
    all_x = np.concatenate([gt_xy[:, 0], ANCHORS[:, 0]])
    all_y = np.concatenate([gt_xy[:, 1], ANCHORS[:, 1]])
    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()

    mx = max((x_max - x_min) * margin_ratio, min_margin)
    my = max((y_max - y_min) * (margin_ratio - 0.1), min_margin)

    ax.set_xlim(x_min - mx, x_max + mx)
    ax.set_ylim(y_min - my, y_max + my)


def _plot_single_trajectory(ax, r, gt_xy):
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], 'k--', linewidth=2.0,
            label="Ground Truth", zorder=1)

    # Che do data_folder: r['pos_xy_list'] chua 5 trajectory rieng
    # (1 per file) cua cung 1 thuat toan -> ve tat ca len cung 1 truc,
    # nhat mau algo, nhat do trong suot, chi 1 nhan trong legend.
    pos_xy_list = r.get('pos_xy_list')
    if pos_xy_list:
        for i, pxy in enumerate(pos_xy_list):
            ax.plot(pxy[:, 0], pxy[:, 1],
                    color=r['color'], linewidth=1.2, alpha=0.75,
                    label=(f"{r['label']} (RMSE={r['rmse_val']:.3f} mm)"
                           if i == 0 else None),
                    zorder=3)
    else:
        ax.plot(r['pos_xy'][:, 0], r['pos_xy'][:, 1],
                color=r['color'], linewidth=1.2, alpha=0.85,
                label=f"{r['label']} (RMSE={r['rmse_val']:.3f} mm)",
                zorder=3)

    for name, pt in zip(["A", "B", "C", "D"], WAYPOINTS[:4]):
        ax.scatter(*pt, s=80, color='black', zorder=20)
        ax.annotate(name, pt, textcoords="offset points",
                    xytext=(6, 4), fontsize=16, fontweight='bold')

    _draw_anchors(ax)
    _set_axes_with_margin(ax, gt_xy)

    ax.set_xlabel("X (mm)", fontsize=16, fontweight='bold')
    ax.set_ylabel("Y (mm)", fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(fontsize=13, loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.3)


def plot_trajectory(run_results: list, gt_xy: np.ndarray,
                    save_path: str = "trajectory.png",
                    separate: bool = SEPARATE_TRAJECTORY_PLOTS):
    if not separate:
        fig, ax = plt.subplots(figsize=(11, 8))   # canvas rộng hơn
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], 'k--', linewidth=2.0,
                label="Ground Truth", zorder=1)

        for i, r in enumerate(run_results):
            pos_xy_list = r.get('pos_xy_list')
            if pos_xy_list:
                for j, pxy in enumerate(pos_xy_list):
                    ax.plot(pxy[:, 0], pxy[:, 1],
                            color=r['color'], linewidth=1.2, alpha=0.70,
                            label=(f"{r['label']} (RMSE={r['rmse_val']:.3f} mm)"
                                   if j == 0 else None),
                            zorder=2 + i)
            else:
                ax.plot(r['pos_xy'][:, 0], r['pos_xy'][:, 1],
                        color=r['color'], linewidth=1.2, alpha=0.80,
                        label=f"{r['label']} (RMSE={r['rmse_val']:.3f} mm)",
                        zorder=2 + i)

        for name, pt in zip(["A", "B", "C", "D"], WAYPOINTS[:4]):
            ax.scatter(*pt, s=80, color='black', zorder=20)
            ax.annotate(name, pt, textcoords="offset points",
                        xytext=(6, 4), fontsize=16, fontweight='bold')

        _draw_anchors(ax)
        _set_axes_with_margin(ax, gt_xy)

        ax.set_xlabel("X (mm)", fontsize=16, fontweight='bold')
        ax.set_ylabel("Y (mm)", fontsize=16, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.legend(fontsize=14, loc='center left', bbox_to_anchor=(1.02, 0.5))
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', alpha=0.3)

        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[✓] Trajectory (chung) → {save_path}")
        plt.show()
        return

    base, ext = os.path.splitext(save_path)
    for r in run_results:
        fig, ax = plt.subplots(figsize=(11, 8))
        _plot_single_trajectory(ax, r, gt_xy)
        out_fp = f"{base}_{r['label'].replace(' ', '_')}{ext}"
        fig.savefig(out_fp, dpi=150, bbox_inches='tight')
        print(f"[✓] Trajectory ({r['label']}) → {out_fp}")
        plt.show()


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────
def _load_runs_single(active_runs):
    """Che do thuong (1 file/algo) -- giu nguyen logic cu."""
    loaded = []
    for fp, lb, c in active_runs:
        print(f"[READ]  {fp}  ({lb}) ...", end=' ', flush=True)
        try:
            pos_xy = parse_log(fp)
            print(f"{len(pos_xy)} điểm")
            loaded.append({'pos_xy': pos_xy, 'label': lb, 'color': c})
        except Exception as e:
            print(f"LỖI: {e}")
    return loaded


def _load_runs_folder(active_runs, folder):
    """
    Che do --data_folder: cho moi algo, doc 5 file
    result_<algo>1..5.csv BEN TRONG `folder`, gop tat ca diem lai
    (pos_xy = tap gop, dung cho RMSE/boxplot/CDF tren tap gop) va giu
    list rieng tung file trong pos_xy_list (dung de ve 5 trajectory
    rieng biet).
    """
    loaded = []
    for fp, lb, c in active_runs:
        print(f"[READ]  {lb}: 5 file (result_..1..5.csv) trong '{folder}' ...")
        pos_xy_concat, per_file = parse_log_folder(fp, lb, folder)
        if pos_xy_concat is None:
            print(f"        [SKIP] Không có file nào hợp lệ cho '{lb}'")
            continue
        n_each = [len(p) for p in per_file]
        print(f"        {len(per_file)} file, {n_each} điểm/file, "
              f"{len(pos_xy_concat)} điểm gộp")
        loaded.append({
            'pos_xy': pos_xy_concat,
            'pos_xy_list': per_file,
            'label': lb,
            'color': c,
        })
    return loaded


def _compute_run_results(loaded, gt_xy, per_file_rmse=False):
    """
    Tinh error/RMSE cho moi run. Neu per_file_rmse=True (che do
    data_folder), tinh THEM RMSE trung binh cong don gian cua 5 file
    rieng le (rmse_mean_per_file) de doi chieu voi RMSE tren tap gop
    (rmse_val) -- ca hai deu duoc in ra, nhung boxplot/CDF/trajectory
    dung tap gop (pos_xy / errors) theo yeu cau.
    """
    run_results = []
    for r in loaded:
        print(f"        {r['label']:<14} ...", end=' ', flush=True)
        errors, nn_pts, err_vecs, gt_idx = compute_nearest_gt(r['pos_xy'], gt_xy)
        rmse_val = rmse(errors)

        rmse_mean_per_file = None
        if per_file_rmse and r.get('pos_xy_list'):
            per_file_rmses = []
            for pxy in r['pos_xy_list']:
                e_i, *_ = compute_nearest_gt(pxy, gt_xy)
                per_file_rmses.append(rmse(e_i))
            rmse_mean_per_file = float(np.mean(per_file_rmses))
            print(f"RMSE(gộp)={rmse_val:.3f} mm  "
                  f"RMSE(TB {len(per_file_rmses)} file)={rmse_mean_per_file:.3f} mm")
        else:
            print(f"RMSE={rmse_val:.3f} mm")

        run_results.append({
            **r,
            'errors'  : errors,
            'nn_pts'  : nn_pts,
            'err_vecs': err_vecs,
            'gt_idx'  : gt_idx,
            'rmse_val': rmse_val,
            'rmse_mean_per_file': rmse_mean_per_file,
        })
    return run_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_folder', default=None,
                        help="Neu truyen, doc 5 file result_<algo>1.csv.."
                             "result_<algo>5.csv cho moi algo (thay vi "
                             "1 file result_<algo>.csv nhu mac dinh), "
                             "gop diem loi lai de tinh RMSE/boxplot/CDF, "
                             "va ve trajectory theo SEPARATE_TRAJECTORY_PLOTS "
                             "(moi algo 1 anh gom 5 trajectory, hoac gop chung).")
    args = parser.parse_args()

    folder_mode = args.data_folder is not None

    active_runs = []
    for fp, lb, c in RUNS:
        if folder_mode:
            base, ext = os.path.splitext(os.path.basename(fp))
            # co it nhat 1 trong 5 file ton tai (BEN TRONG data_folder)
            # thi coi la active
            candidates = [os.path.join(args.data_folder, f"{base}{i}{ext}")
                          for i in range(1, 6)]
            if any(os.path.exists(resolve_result_file(p)) for p in candidates):
                active_runs.append((fp, lb, c))
            else:
                print(f"[SKIP] Không tìm thấy file nào cho '{lb}' trong "
                      f"'{args.data_folder}' (kỳ vọng {base}1{ext}.."
                      f"{base}5{ext}) → bỏ qua")
        else:
            resolved = resolve_result_file(fp)
            if os.path.exists(resolved):
                active_runs.append((resolved, lb, c))
            else:
                print(f"[SKIP] '{fp}' không tồn tại → bỏ qua '{lb}'")

    if not active_runs:
        print("[ERROR] Không có file log nào hợp lệ.")
        sys.exit(1)

    if folder_mode:
        loaded = _load_runs_folder(active_runs, args.data_folder)
    else:
        loaded = _load_runs_single(active_runs)

    if not loaded:
        print("[ERROR] Không parse được file nào.")
        sys.exit(1)

    print(f"\n[GT]    Tạo ground truth (spacing={GT_SPACING} mm, v={SPEED} mm/s) ...")
    gt_xy, total_time = build_ground_truth(WAYPOINTS, SPEED, GT_SPACING)
    total_path = np.linalg.norm(np.diff(WAYPOINTS, axis=0), axis=1).sum()
    print(f"        Path={total_path:.0f} mm  Time={total_time:.1f}s  "
          f"GT_points={len(gt_xy)}")

    print("\n[CALC]  Nearest-neighbor error (KD-Tree) ...")
    run_results = _compute_run_results(loaded, gt_xy, per_file_rmse=folder_mode)

    print_stability_table(run_results)

    gt_edge_idx  = label_edges(WAYPOINTS, gt_xy)
    edge_results = edge_breakdown(run_results, gt_edge_idx)
    print_edge_table(edge_results)

    print("[PLOT]  CDF ...")
    plot_cdf(run_results, "cdf_mcc.png")

    print("[PLOT]  Trajectory ...")
    plot_trajectory(run_results, gt_xy, "trajectory.png")

    # print("[PLOT]  Box plot (overall) ...")
    # plot_boxplot_overall(run_results, folder_mode, "box_mcc.png")

if __name__ == "__main__":
    main()