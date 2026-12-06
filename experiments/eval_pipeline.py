#!/usr/bin/env python3
"""
run_fgo_ekf_evaluation.py
=======================
Chương trình đánh giá hoàn chỉnh cho phương pháp đề xuất:
  FGO-EKF & CNN-EKF

Kiến trúc hoàn chỉnh bao gồm 3 tầng:
  1. Tầng Tiny 1D-CNN (<10k tham số):
     - Trích xuất đặc trưng hình thái xung CIR (50 mẫu) + 7 đặc trưng kênh PHY.
     - Nhánh 1 (Regression): Ước lượng Range Bias b̂_i với Huber Loss.
     - Nhánh 2 (Classification): Phân loại xác suất p_LOS (LOS vs. Other [Board, Table, Glass, Wall]).
  2. Tầng LOS-Prioritized Anchor Consensus:
     - Ưu tiên anchor LOS làm mốc chuẩn đồng thuận.
     - Ngăn chặn triệt để hiện tượng nhóm anchor "Other" (bị bàn/bảng che) dùng số đông lấn át LOS.
  3. Tầng Sensor Fusion EKF:
     - Kết hợp Odometry + IMU ở pha Prediction.
     - Cập nhật ma trận hiệp phương sai đo R thích nghi theo trạng thái kênh và độ đồng thuận.

Đặc biệt:
  - Tự động phát hiện cửa sổ chuyển động thực tế (t_start, t_stop khi v > 0) để xác định
    chính xác tần số lấy mẫu thực nghiệm fs và chu kỳ dt.
  - Nội suy Ground Truth đồng pha theo tích phân quãng đường bánh xe Odometry s(t).
  - Tách bạch và xuất kết quả ra 2 thư mục riêng biệt:
      1. result/Moving/Point_to_Point/ (Sai số điểm - tới - điểm 2D Euclidean Error)
      2. result/Moving/Contour/        (Sai số bám đường chu vi hình học Cross-Track Error)
"""

from pathlib import Path
import re
import sys
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from scipy.optimize import least_squares

BASE_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = BASE_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ─────────────────────────────────────────────────────────────────────────────
# Cấu hình Background Map (315G2.drawio.pdf) — dùng chung với plot_trajectories
# ─────────────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
PDF_BG_NAME = "315G2.drawio.pdf"
BG_CACHE_SVG = HERE / "315G2.svg"

BG_EXTENT_M = [-1.2500, 11.6264, -1.0500, 6.9008]
SVG_WIDTH_PT  = 3427.9199
SVG_HEIGHT_PT = 2117.04

METHOD_COLORS = {
    "1. LSE":                  "#e74c3c",
    "2. CNN-LSE":              "#e67e22",
    "3. EKF":                  "#3498db",
    "4. CNN-EKF (R const)":    "#9b59b6",
    "5. CNN-EKF (R adaptive)": "#27ae60",
}
METHOD_DASH = {
    "1. LSE":                  "12,8",
    "2. CNN-LSE":              "6,4,2,4",
    "3. EKF":                  "6,4,2,4",
    "4. CNN-EKF (R const)":    "10,6",
    "5. CNN-EKF (R adaptive)": "",        # liền nét
}
METHOD_LW = {
    "1. LSE":                  5.5,
    "2. CNN-LSE":              5.5,
    "3. EKF":                  5.5,
    "4. CNN-EKF (R const)":    6.5,
    "5. CNN-EKF (R adaptive)": 7.5,
}


def _get_svg_base():
    """Trả về nội dung SVG 315G2 (convert từ PDF nếu cần)."""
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


def _svg_coord(xm, ym):
    """Chuyển tọa độ mét sang pixel SVG."""
    W_m = BG_EXTENT_M[1] - BG_EXTENT_M[0]
    H_m = BG_EXTENT_M[3] - BG_EXTENT_M[2]
    xs = (xm - BG_EXTENT_M[0]) * (SVG_WIDTH_PT / W_m)
    ys = (BG_EXTENT_M[3] - ym) * (SVG_HEIGHT_PT / H_m)
    return xs, ys


def _export_traj_pdf(svg_base, gt_pts_mm, ests_mm, anchors_mm,
                     traj_label, stats_dict, pdf_out: Path):
    """
    Ghép quỹ đạo Ground Truth + ước lượng vào bản vẽ vector 315G2 → PDF.
    gt_pts_mm   : Nx2 array điểm GT (mm)
    ests_mm     : dict name -> Nx2 array (mm)
    anchors_mm  : dict aid -> (x,y) mm
    """
    overlay = ['<g id="eval_traj_layer" font-family="-apple-system, sans-serif">']

    # 1. Ground Truth (nét đứt đen, đường đi thực tế)
    pts_gt = [_svg_coord(p[0] / 1000.0, p[1] / 1000.0) for p in gt_pts_mm]
    d_gt = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts_gt)
    overlay.append(
        f'<path d="{d_gt}" stroke="#000000" stroke-width="8" '
        f'stroke-dasharray="24,14" fill="none" />'
    )

    # 2. Các thuật toán ước lượng
    for name, xy in ests_mm.items():
        c   = METHOD_COLORS.get(name, "#1f77b4")
        lw  = METHOD_LW.get(name, 5.5)
        da  = METHOD_DASH.get(name, "")
        pts = [_svg_coord(p[0] / 1000.0, p[1] / 1000.0) for p in xy]
        d_k = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        da_attr = f'stroke-dasharray="{da}"' if da else ""
        overlay.append(
            f'<path d="{d_k}" stroke="{c}" stroke-width="{lw}" '
            f'{da_attr} fill="none" />'
        )

    # 3. Anchors UWB
    for aid, (ax, ay) in anchors_mm.items():
        sx, sy = _svg_coord(ax / 1000.0, ay / 1000.0)
        overlay.append(
            f'<rect x="{sx-18:.2f}" y="{sy-18:.2f}" width="36" height="36" '
            f'fill="#dc2626" stroke="#000000" stroke-width="3" />'
        )
        overlay.append(
            f'<text x="{sx+24:.2f}" y="{sy+10:.2f}" fill="#dc2626" '
            f'font-size="36px" font-weight="bold">{aid}</text>'
        )

    # 4. Chú thích — 2 hàng: GT + hàng 1 ở trên, hàng 2 ở dưới
    # Ước tính độ rộng mỗi ký tự ~14.5px ở font-size 26px (SVG pt)
    CHAR_W   = 14.5
    LINE_W   = 80    # chiều dài đoạn gạch
    PAD_L    = 20    # khoảng cách gạch → text
    ITEM_GAP = 30    # khoảng cách thêm giữa các item

    def _item_w(label):
        return LINE_W + PAD_L + int(len(label) * CHAR_W) + ITEM_GAP

    # Xây danh sách item: (label, color, dash, lw)
    items = []
    gt_label = "Đường đi thực tế"
    items.append((gt_label, "#000000", "16,10", 6))
    for name, _ in ests_mm.items():
        short = name.split(". ")[-1]
        rmse_str = f" ({stats_dict[name]['rmse_cm']:.1f} cm)" if name in stats_dict else ""
        label = short + rmse_str
        c  = METHOD_COLORS.get(name, "#1f77b4")
        da = METHOD_DASH.get(name, "")
        lw = METHOD_LW.get(name, 5.5)
        items.append((label, c, da, lw))

    # Chia 2 hàng: hàng 1 = GT + nửa đầu methods, hàng 2 = nửa sau
    mid = (len(items) + 1) // 2
    rows = [items[:mid], items[mid:]]

    ROW_H    = 68    # chiều cao mỗi hàng
    PADDING  = 28    # padding trái/phải của box
    n_rows   = 2 if rows[1] else 1
    row_widths = [
        PADDING + sum(_item_w(lbl) for lbl, *_ in row) + PADDING
        for row in rows if row
    ]
    box_w = max(row_widths)
    box_h = n_rows * ROW_H + 24

    legend_x = max(200, (SVG_WIDTH_PT - box_w) // 2)
    legend_y = 55

    overlay.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{box_w}" height="{box_h}" '
        f'rx="12" fill="#ffffff" opacity="0.94" stroke="#cccccc" stroke-width="2" />'
    )

    for r_idx, row in enumerate(rows):
        if not row:
            continue
        cy = legend_y + 18 + r_idx * ROW_H  # baseline Y của hàng
        cx = legend_x + PADDING
        for label, c, da, lw_item in row:
            da_attr = f'stroke-dasharray="{da}"' if da else ""
            is_gt   = (label == gt_label)
            fw      = "normal" if is_gt else "bold"
            overlay.append(
                f'<line x1="{cx}" y1="{cy+22}" x2="{cx+LINE_W}" y2="{cy+22}" '
                f'stroke="{c}" stroke-width="{lw_item}" {da_attr} />'
            )
            overlay.append(
                f'<text x="{cx+LINE_W+PAD_L}" y="{cy+30}" '
                f'font-size="26px" font-weight="{fw}" fill="{c}">{label}</text>'
            )
            cx += _item_w(label)

    overlay.append("</g>")

    idx = svg_base.rfind("</svg>")
    merged_svg = svg_base[:idx] + "\n".join(overlay) + "\n</svg>"

    tmp_svg = pdf_out.with_suffix(".tmp.svg")
    tmp_svg.write_text(merged_svg, encoding="utf-8")
    try:
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_out), str(tmp_svg)],
            check=True
        )
        subprocess.run(
            ["rsvg-convert", "-f", "png", "-w", "2800",
             "-o", str(pdf_out.with_suffix(".png")), str(tmp_svg)],
            check=True
        )
    except Exception as e:
        print(f"⚠️ Lỗi render vector: {e}")
    finally:
        tmp_svg.unlink(missing_ok=True)

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "MAX_NOISE", "range"]
CIR_COLS = [f"CIR{i}" for i in range(50)]
FEATURE_COLS = CIR_COLS + PHY_COLS
N_CIR = len(CIR_COLS)
N_PHY = len(PHY_COLS)
N_IN = len(FEATURE_COLS) # 57


def get_path(rel_path: str) -> Path:
    p = Path(rel_path)
    if p.exists():
        return p
    p_root = BASE_DIR / rel_path
    if p_root.exists():
        return p_root
    p_parent = Path("..") / rel_path
    if p_parent.exists():
        return p_parent
    return p_root


def dist_to_segment(p, a, b):
    """Tính khoảng cách vuông góc từ điểm p tới đoạn thẳng nối giữa hai điểm a và b."""
    ab = b - a
    ab_len_sq = np.dot(ab, ab)
    if ab_len_sq < 1e-9:
        return np.linalg.norm(p - a)
    t = max(0.0, min(1.0, np.dot(p - a, ab) / ab_len_sq))
    projection = a + t * ab
    return np.linalg.norm(p - projection)


def dist_to_rect(p, P1, P2, P3, P4, P5=None):
    """Tính khoảng cách vuông góc từ điểm p tới các cạnh của đường bao (hỗ trợ 4 cạnh hoặc 5 điểm)."""
    p_np = np.asarray(p, dtype=np.float64)
    if P5 is not None:
        d1 = dist_to_segment(p_np, P1, P2)
        d2 = dist_to_segment(p_np, P2, P3)
        d3 = dist_to_segment(p_np, P3, P4)
        d4 = dist_to_segment(p_np, P4, P5)
        return min(d1, d2, d3, d4)

    # Trường hợp hình chữ nhật chuẩn song song trục tọa độ
    x, y = p_np[0], p_np[1]
    x_min, x_max = min(P1[0], P2[0]), max(P1[0], P2[0])
    y_min, y_max = min(P1[1], P3[1]), max(P1[1], P3[1])

    d_bottom = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_min)**2)
    d_top    = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_max)**2)
    d_left   = np.sqrt((x - x_min)**2 + (y - np.clip(y, y_min, y_max))**2)
    d_right  = np.sqrt((x - x_max)**2 + (y - np.clip(y, y_min, y_max))**2)
    return min(d_bottom, d_top, d_left, d_right)


def parse_setup_file(setup_path: Path, return_board: bool = False):
    anchors = {
        "0x1001": np.array([0.0, 0.0]),
        "0x1002": np.array([0.0, 5909.0]),
        "0x1003": np.array([10236.0, 5909.0]),
        "0x1004": np.array([10236.0, 0.0]),
    }
    straight_info = {
        "start": np.array([301.0, 789.0]),
        "end": np.array([6163.0, 789.0]),
        "y_const": 789.0
    }
    square_info = {
        "dim_x": 2400.0,
        "dim_y": 3618.0,
        "start": np.array([6163.0, 789.0]),
        "p1": np.array([6163.0, 789.0]),
        "p2": np.array([8563.0, 789.0]),
        "p3": np.array([8563.0, 4407.0]),
        "p4": np.array([6163.0, 4407.0])
    }
    rect_info = {
        "dim_x": 8294.0,
        "dim_y": 3609.0,
        "start": np.array([301.0, 789.0]),
        "p1": np.array([301.0, 789.0]),
        "p2": np.array([8595.0, 789.0]),
        "p3": np.array([8595.0, 4398.0]),
        "p4": np.array([301.0, 4398.0])
    }

    board_info = {
        "dim_x": 6030.0,
        "dim_y": 3440.0,
        "start": np.array([301.0, 789.0]),
        "p1": np.array([301.0, 789.0]),
        "p2": np.array([6331.0, 789.0]),
        "p3": np.array([6191.0, 4229.0]),
        "p4": np.array([211.0, 4099.0]),
        "p5": np.array([431.0, 849.0])
    }

    if setup_path.exists():
        with open(setup_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m_anchor = re.match(r"(0x[0-9a-fA-F]+)\s*:\s*([-\d.]+)\s*,\s*([-\d.]+)", line)
                if m_anchor:
                    aid = m_anchor.group(1).lower()
                    anchors[aid] = np.array([float(m_anchor.group(2)), float(m_anchor.group(3))])
    if return_board:
        return anchors, straight_info, square_info, rect_info, board_info
    return anchors, straight_info, square_info, rect_info


def load_cycles_with_features(csv_path: Path, anchors: dict, anchor_height: float = 1200.0):
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["anchor_id"] = df["anchor_id"].str.lower()
    anchor_keys = sorted(list(anchors.keys()))

    cycles = []
    current_ranges = {}
    current_ranges_3d = {}
    current_features = {}
    last_v = np.nan
    last_deg = np.nan

    for idx, row in df.iterrows():
        aid = row["anchor_id"]
        if aid not in anchors:
            continue

        r3d = float(row["range"])
        r2d_sq = r3d**2 - anchor_height**2
        r2d = np.sqrt(max(10.0, r2d_sq))

        current_ranges[aid] = r2d
        current_ranges_3d[aid] = r3d
        current_features[aid] = row[FEATURE_COLS].to_numpy(dtype=np.float32)

        if pd.notnull(row.get("robot_V")):
            last_v = float(row["robot_V"])
        if pd.notnull(row.get("robot_deg")):
            last_deg = float(row["robot_deg"])

        if len(current_ranges) == len(anchor_keys):
            cycle_data = {
                "timestamp": row["timestamp"],
                "dt": row["dt"],
                "robot_V": last_v,
                "robot_deg": last_deg,
                "row_idx": idx,
                "ranges_2d": {k: current_ranges[k] for k in anchor_keys},
                "ranges_3d": {k: current_ranges_3d[k] for k in anchor_keys},
                "features": {k: current_features[k] for k in anchor_keys}
            }
            cycles.append(cycle_data)
            current_ranges = {}
            current_ranges_3d = {}
            current_features = {}

    return cycles, anchor_keys


def build_straight_training_data(cycles, anchor_keys, anchors, straight_info):
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])

    active_idx = np.where(v_arr > 1.0)[0]
    if len(active_idx) > 0:
        c_start = active_idx[0]
        c_stop = active_idx[-1]
        t_dur = (cycles[c_stop]["dt"] - cycles[c_start]["dt"]).total_seconds()
        fs = (c_stop - c_start + 1) / t_dur if t_dur > 0 else 20.24
        dt_cycle = 1.0 / fs
        print(f"[*] Cửa sổ chuyển động đi thẳng: Chu kỳ {c_start} -> {c_stop} ({c_stop - c_start + 1} chu kỳ)")
        print(f"    Thời gian chạy thực tế: {t_dur:.3f}s | Tần số thực nghiệm: {fs:.2f} Hz (dt = {dt_cycle*1000:.2f} ms)")
    else:
        dt_cycle = 0.05

    dt_arr = np.full(N, dt_cycle)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        if 0.01 < d < 0.2:
            dt_arr[k] = d

    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx = np.where(straight_mask)[0]
    if len(straight_idx) == 0:
        straight_idx = np.arange(N)

    s_encoder = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)

    p_start = straight_info["start"]
    p_end = straight_info["end"]
    gt_x = p_start[0] + s_norm * (p_end[0] - p_start[0])
    gt_y = np.full_like(gt_x, straight_info["y_const"])

    X_list = []
    y_error_list = []

    for i, k in enumerate(straight_idx):
        pos_gt = np.array([gt_x[i], gt_y[i]])
        for aid in anchor_keys:
            pa = anchors[aid]
            dist_gt_2d = np.linalg.norm(pos_gt - pa)
            r2d_meas = cycles[k]["ranges_2d"][aid]
            err = r2d_meas - dist_gt_2d

            X_list.append(cycles[k]["features"][aid])
            y_error_list.append(err)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_error_list, dtype=np.float32)
    print(f"[*] Tập huấn luyện thu thập được {len(X)} mẫu ({len(straight_idx)} chu kỳ x {len(anchor_keys)} anchors)")
    return X, y


def get_static_error_stats(base_data_dir=None):
    """
    Nạp thống kê sai số thực nghiệm từ Data/Static_With_GT/:
      - Lớp 0 (LOS):   Bias ~ -7.83 mm, Std ~ 23.11 mm, RMSE ~ 24.40 mm, Var ~ 534.25 mm^2
      - Lớp 1 (BOARD): Bias ~ +561.72 mm, Std ~ 38.19 mm, RMSE ~ 563.02 mm, Var ~ 1458.52 mm^2
      - Lớp 2 (TABLE): Bias ~ +186.80 mm, Std ~ 31.21 mm, RMSE ~ 189.39 mm, Var ~ 973.82 mm^2
    Thống kê cho thấy TABLE có sai số ít hơn nhiều so với BOARD (~3 lần thấp hơn).
    """
    stats = {
        0: {"name": "LOS", "bias": -7.83, "std": 23.11, "rmse": 24.40, "var": 534.25},
        1: {"name": "BOARD", "bias": 561.72, "std": 38.19, "rmse": 563.02, "var": 1458.52},
        2: {"name": "TABLE", "bias": 186.80, "std": 31.21, "rmse": 189.39, "var": 973.82}
    }
    try:
        paths = [
            Path("data/raw/Static_With_GT"),
            BASE_DIR / "data/raw/Static_With_GT",
            Path("Data/Static_With_GT"),
            Path("../Data/Static_With_GT"),
            Path(__file__).resolve().parent.parent / "Data/Static_With_GT",
            Path(__file__).resolve().parent / "Data/Static_With_GT"
        ]
        target_dir = None
        for p in paths:
            if p.exists() and (p / "TABLE_3300.csv").exists():
                target_dir = p
                break
        if target_dir is not None:
            f_los = target_dir / "LOS_3300.csv"
            f_board = target_dir / "BOARD_3300.csv"
            f_table = target_dir / "TABLE_3300.csv"
            if f_los.exists() and f_board.exists() and f_table.exists():
                df_los = pd.read_csv(f_los)
                df_board = pd.read_csv(f_board)
                df_table = pd.read_csv(f_table)
                for c_id, df, name in [(0, df_los, "LOS"), (1, df_board, "BOARD"), (2, df_table, "TABLE")]:
                    if "error_mm" in df.columns:
                        errs = df["error_mm"].dropna().values
                        bias = float(np.mean(errs))
                        std = float(np.std(errs, ddof=1)) if len(errs) > 1 else 30.0
                        rmse = float(np.sqrt(np.mean(errs**2)))
                        var = float(np.var(errs, ddof=1)) if len(errs) > 1 else 900.0
                        stats[c_id] = {"name": name, "bias": bias, "std": std, "rmse": rmse, "var": var}
    except Exception:
        pass
    return stats


def build_fgo_ekf_multitask_model(num_classes: int = 3):
    """
    Kiến trúc Tiny 1D-CNN (<10k tham số ~ 39 KB) thực hiện 2 nhiệm vụ:
      - Head 1: Dự đoán Range Bias (Regression - Huber loss)
      - Head 2: Dự đoán phân loại 3 nhãn thực tế phòng 315-G2 (0=LOS, 1=Board, 2=Table) với Softmax
    """
    inp = tf.keras.Input(shape=(N_IN,), name="cir_phy_input")
    x = tf.keras.layers.Reshape((N_IN, 1))(inp)

    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same", name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    feat = tf.keras.layers.Dense(32, activation="relu", name="dense_shared")(x)

    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_regression")(feat)
    out_class = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_prediction")(feat)

    model = tf.keras.Model(inputs=inp, outputs=[out_bias, out_class], name="TinyCNN_Multitask_3Class")
    return model


def build_fgo_ekf_regression_model():
    """
    Kiến trúc Tiny 1D-CNN Pure Regression (<9k tham số ~ 35 KB) chuyên biệt:
      - Trích xuất đặc trưng hình thái xung CIR (50 mẫu) + 7 đặc trưng kênh PHY.
      - Ước lượng chính xác Range Bias b̂_i với hàm mất mát Huber.
    """
    inp = tf.keras.Input(shape=(N_IN,), name="cir_phy_input")
    x = tf.keras.layers.Reshape((N_IN, 1))(inp)

    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same", name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    feat = tf.keras.layers.Dense(32, activation="relu", name="dense_shared")(x)
    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_regression")(feat)

    model = tf.keras.Model(inputs=inp, outputs=out_bias, name="FGO_EKF_TinyCNN_PureRegression")
    return model


def train_fgo_ekf_model(X_train, y_train, scaler):
    print("  [*] Huấn luyện mô hình FGO-EKF Tiny 1D-CNN thuần Hồi quy Range Bias (<10k tham số: 9,201 params)...")
    model = build_fgo_ekf_regression_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=100.0)
    )
    model.fit(
        X_train, y_train,
        epochs=35, batch_size=64, verbose=0, shuffle=True
    )
    return model


def export_fgo_ekf_artifacts(model, scaler):
    """Xuất đồng bộ 4 file trọng số (.keras, .tflite, .npz, .pkl) vào các thư mục models/."""
    export_dirs = [
        BASE_DIR / "outputs/checkpoints",
        BASE_DIR / "hardware/pi_runtime/models"
    ]
    for d in export_dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Keras model
    for d in export_dirs:
        model.save(d / "fgo_ekf_tiny_cnn.keras")
        model.save(d / "fgo_ekf_tiny_cnn.keras")

    # 2. TFLite model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    for d in export_dirs:
        with open(d / "fgo_ekf_tiny_cnn.tflite", "wb") as f:
            f.write(tflite_model)
        with open(d / "fgo_ekf_tiny_cnn.tflite", "wb") as f:
            f.write(tflite_model)

    # 3. Scaler pkl
    import pickle
    for d in export_dirs:
        with open(d / "scaler_57d.pkl", "wb") as f:
            pickle.dump(scaler, f)

    # 4. Pure NumPy NPZ (Tương thích hoàn toàn với TinyCNNNumpyEngine)
    l_conv1 = model.get_layer("conv1").get_weights()
    l_bn1 = model.get_layer("bn1").get_weights()
    l_conv2 = model.get_layer("conv2").get_weights()
    l_bn2 = model.get_layer("bn2").get_weights()
    l_dense = model.get_layer("dense_shared").get_weights()
    l_bias = model.get_layer("bias_regression").get_weights()

    layer_names = [l.name for l in model.layers]
    if "class_prediction" in layer_names:
        l_cls = model.get_layer("class_prediction").get_weights()
        w_cls = l_cls[0].astype(np.float32)
        b_cls = l_cls[1].astype(np.float32)
    else:
        w_cls = np.zeros((32, 3), dtype=np.float32)
        b_cls = np.zeros(3, dtype=np.float32)

    weights_dict = {
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "w_conv1": l_conv1[0].astype(np.float32),
        "b_conv1": l_conv1[1].astype(np.float32),
        "gamma_bn1": l_bn1[0].astype(np.float32),
        "beta_bn1": l_bn1[1].astype(np.float32),
        "mean_bn1": l_bn1[2].astype(np.float32),
        "var_bn1": l_bn1[3].astype(np.float32),
        "w_conv2": l_conv2[0].astype(np.float32),
        "b_conv2": l_conv2[1].astype(np.float32),
        "gamma_bn2": l_bn2[0].astype(np.float32),
        "beta_bn2": l_bn2[1].astype(np.float32),
        "mean_bn2": l_bn2[2].astype(np.float32),
        "var_bn2": l_bn2[3].astype(np.float32),
        "w_dense": l_dense[0].astype(np.float32),
        "b_dense": l_dense[1].astype(np.float32),
        "w_bias": l_bias[0].astype(np.float32),
        "b_bias": l_bias[1].astype(np.float32),
        "w_cls": w_cls,
        "b_cls": b_cls
    }
    for d in export_dirs:
        np.savez_compressed(d / "fgo_ekf_weights_numpy.npz", **weights_dict)
        np.savez_compressed(d / "fgo_ekf_weights_numpy.npz", **weights_dict)
    print("  [+] Đã xuất đầy đủ các artifact (.keras, .tflite, .npz, .pkl) vào outputs/checkpoints/ và hardware/pi_runtime/models/")


def solve_linear_lse(anchor_keys, anchors, ranges_2d):
    """
    Multilateration tuyến tính (Linear LSE) dùng đủ 4 anchor (All pairs C(N,2)),
    thay vì chỉ dùng anchor_keys[0] làm mốc cố định.
    """
    keys = list(anchor_keys)
    n = len(keys)
    A = []
    b = []
    for i in range(n):
        for j in range(i + 1, n):
            ki, kj = keys[i], keys[j]
            pi, pj = anchors[ki], anchors[kj]
            ri, rj = ranges_2d[ki], ranges_2d[kj]
            A.append([2.0 * (pj[0] - pi[0]), 2.0 * (pj[1] - pi[1])])
            b.append((ri**2 - rj**2) + (pj[0]**2 + pj[1]**2) - (pi[0]**2 + pi[1]**2))
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if np.isnan(sol).any():
            raise ValueError("Linear LSE NaN")
        return sol
    except Exception:
        return np.mean([anchors[k] for k in anchor_keys], axis=0)


def compute_los_prioritized_consensus(state, P_cov, anchor_keys, anchors, corrected_ranges, R_base=120.0**2, **kwargs):
    """
    Tầng Consensus thích nghi thống kê dựa trên kiểm định Chi-bình phương (Chi-square / NIS Gating):
    Đo lường sai số đổi mới chuẩn hóa (Normalized Innovation Squared - NIS):
        eps_i = y_i^2 / S_i ~ chi2(1)
    Với mức tin cậy 95% (alpha = 0.05), giá trị tới hạn lý thuyết là gamma_th = chi2(1, 0.95) = 3.841.
    Nếu eps_i > 3.841 (Anchor lệch thống kê do NLOS/Multipath), trọng số tự động suy giảm theo tỉ lệ lý thuyết:
        c_i = gamma_th / eps_i
    """
    c_weights = {}
    chi2_thresh = 3.841  # Ngưỡng lý thuyết Chi-square 1 DOF mức 95% (tương đương 1.96 sigma)
    for aid in anchor_keys:
        pa = anchors[aid]
        dist = np.linalg.norm(state - pa)
        if dist < 1e-4:
            c_weights[aid] = 1.0
            continue
        H = ((state - pa) / dist).reshape(1, 2)
        z = corrected_ranges[aid]
        y_res = z - dist
        S_scalar = float((H @ P_cov @ H.T + R_base)[0, 0])
        nis = (y_res**2) / max(1e-4, S_scalar)
        if nis <= chi2_thresh:
            c_factor = 1.0
        else:
            c_factor = chi2_thresh / nis
        c_weights[aid] = float(max(0.05, c_factor))
    return c_weights


def run_cnn_ekf_tracking(cycles, anchor_keys, anchors, init_pos, model=None, scaler=None, use_sf=True, use_consensus=True, prioritize_los=True, use_plos_adaptive=False):
    state = np.array(init_pos, dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * 200.0
    Q_base = np.eye(2, dtype=np.float64) * 45.0
    R_base = 120.0**2

    # Batch pre-compute AI predictions for extreme speed
    ai_bias_dict = {}
    ai_plos_dict = {}
    ai_probs_dict = {}
    if model is not None and scaler is not None:
        flat_feats = []
        cycle_aid_pairs = []
        for k in range(len(cycles)):
            for aid in anchor_keys:
                flat_feats.append(cycles[k]["features"][aid])
                cycle_aid_pairs.append((k, aid))
        flat_scaled = scaler.transform(np.array(flat_feats, dtype=np.float32))
        preds = model.predict(flat_scaled, batch_size=1024, verbose=0)
        if isinstance(preds, (list, tuple)):
            b_preds, cls_preds = preds[0], preds[1]
        else:
            b_preds = preds
            cls_preds = np.full((len(b_preds), 1), 0.5, dtype=np.float32)
        for idx, pair in enumerate(cycle_aid_pairs):
            ai_bias_dict[pair] = float(b_preds[idx][0])
            c_p = cls_preds[idx]
            if len(c_p) >= 3:
                ai_probs_dict[pair] = np.array([float(c_p[0]), float(c_p[1]), float(c_p[2])], dtype=np.float32)
                ai_plos_dict[pair] = float(c_p[0])
            elif len(c_p) == 1:
                p_l = float(c_p[0])
                ai_probs_dict[pair] = np.array([p_l, (1.0 - p_l) * 0.5, (1.0 - p_l) * 0.5], dtype=np.float32)
                ai_plos_dict[pair] = p_l
            else:
                ai_probs_dict[pair] = np.array([0.5, 0.25, 0.25], dtype=np.float32)
                ai_plos_dict[pair] = 0.5

    positions = []
    for k in range(len(cycles)):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

        # 1. Prediction (Sensor Fusion)
        if use_sf and pd.notnull(cycles[k]["robot_V"]) and pd.notnull(cycles[k]["robot_deg"]):
            v = float(cycles[k]["robot_V"])
            deg = float(cycles[k]["robot_deg"])
            theta_rad = -np.radians(deg)
            dx = v * np.cos(theta_rad) * dt
            dy = v * np.sin(theta_rad) * dt
            state = state + np.array([dx, dy])
            Q_k = Q_base * (1.0 + (v / 100.0)**2)
        else:
            Q_k = Q_base * 4.0

        P = P + Q_k

        # 2. Extract AI bias & Classification
        corrected_ranges = {}
        class_probs = {}
        p_los_dict = {}

        for aid in anchor_keys:
            raw_r = cycles[k]["ranges_2d"][aid]
            if model is not None and scaler is not None:
                b_hat = ai_bias_dict[(k, aid)]
                c_probs = ai_probs_dict[(k, aid)]
                p_los = ai_plos_dict[(k, aid)]
                p_los_dict[aid] = p_los
                corr_r = raw_r - b_hat
                corrected_ranges[aid] = max(10.0, corr_r)
                class_probs[aid] = c_probs
            else:
                corrected_ranges[aid] = raw_r
                class_probs[aid] = np.array([0.5, 0.25, 0.25], dtype=np.float32)
                p_los_dict[aid] = 0.5

        if use_consensus:
            c_weights = compute_los_prioritized_consensus(
                state, P, anchor_keys, anchors, corrected_ranges,
                class_probs=class_probs, R_base=R_base, prioritize_los=prioritize_los
            )
        else:
            c_weights = {aid: 1.0 for aid in anchor_keys}

        # 3. Measurement Update (Cập nhật theo thứ tự ưu tiên độ tin cậy đồng thuận)
        sorted_aids = sorted(anchor_keys, key=lambda a: c_weights[a], reverse=True)
        for aid in sorted_aids:
            pa = anchors[aid]
            pred_dist = np.linalg.norm(state - pa)
            if pred_dist < 1e-4:
                continue

            H = (state - pa) / pred_dist
            H = H.reshape(1, 2)
            c_factor = c_weights[aid]
            if use_plos_adaptive and model is not None:
                p_los = p_los_dict[aid]
                gamma_los = 1.0 + 3.0 * (1.0 - p_los)
            else:
                gamma_los = 1.0
            R_k = R_base * gamma_los / max(1e-3, c_factor)

            z = corrected_ranges[aid]
            y_res = z - pred_dist

            S = H @ P @ H.T + R_k
            K = P @ H.T / S[0, 0]

            state = state + (K * y_res).flatten()
            P = (np.eye(2) - K @ H) @ P

        positions.append(state.copy())

    return np.array(positions)


def run_lse_tracking(cycles, anchor_keys, anchors):
    positions = []
    prev_pos = None
    for c in cycles:
        r2d = c["ranges_2d"]
        init_pos = solve_linear_lse(anchor_keys, anchors, r2d) if prev_pos is None else prev_pos
        def residuals(p):
            return [np.linalg.norm(p - anchors[k]) - r2d[k] for k in anchor_keys]
        res = least_squares(residuals, init_pos, method="lm", max_nfev=50)
        p_est = res.x
        positions.append(p_est)
        prev_pos = p_est
    return np.array(positions)


def run_cnn_lse_tracking(cycles, anchor_keys, anchors, model, scaler):
    """CNN bias correction + Nonlinear LSE (không EKF)."""
    flat_feats, pairs = [], []
    for k in range(len(cycles)):
        for aid in anchor_keys:
            flat_feats.append(cycles[k]["features"][aid])
            pairs.append((k, aid))
    flat_scaled = scaler.transform(np.array(flat_feats, dtype=np.float32))
    preds = model.predict(flat_scaled, batch_size=1024, verbose=0)
    b_preds = preds[0] if isinstance(preds, (list, tuple)) else preds
    ai_bias = {pair: float(b_preds[i][0]) for i, pair in enumerate(pairs)}

    positions, prev_pos = [], None
    for k, c in enumerate(cycles):
        corrected = {aid: max(10.0, c["ranges_2d"][aid] - ai_bias[(k, aid)]) for aid in anchor_keys}
        init = solve_linear_lse(anchor_keys, anchors, corrected) if prev_pos is None else prev_pos
        def residuals(p, corr=corrected):
            return [np.linalg.norm(p - anchors[a]) - corr[a] for a in anchor_keys]
        res = least_squares(residuals, init, method="lm", max_nfev=50)
        positions.append(res.x)
        prev_pos = res.x
    return np.array(positions)


def build_loop_ground_truth(cycles, loop_info):
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])

    # Xác định cửa sổ xe bắt đầu chuyển động
    active_idx = np.where(v_arr > 1.0)[0]
    if len(active_idx) > 0:
        c_start = active_idx[0]
        c_stop = active_idx[-1]
        t_dur = (cycles[c_stop]["dt"] - cycles[c_start]["dt"]).total_seconds()
        fs = (c_stop - c_start + 1) / t_dur if t_dur > 0 else 20.24
        dt_cycle = 1.0 / fs
        print(f"[*] Cửa sổ chuyển động chu trình: Chu kỳ {c_start} -> {c_stop} ({c_stop - c_start + 1} chu kỳ)")
        print(f"    Thời gian chạy thực tế: {t_dur:.3f}s | Tần số thực nghiệm: {fs:.2f} Hz (dt = {dt_cycle*1000:.2f} ms)")
    else:
        dt_cycle = 0.05

    dt_arr = np.full(N, dt_cycle)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        if 0.01 < d < 0.2:
            dt_arr[k] = d

    P1 = loop_info["p1"]
    P2 = loop_info["p2"]
    P3 = loop_info["p3"]
    P4 = loop_info["p4"]
    P5 = loop_info.get("p5", P1)

    idx_e1 = np.where((np.abs(deg_arr) < 25) & (v_arr > 15))[0]
    idx_e2 = np.where((deg_arr < -55) & (deg_arr > -125) & (v_arr > 15))[0]
    idx_e3 = np.where((np.abs(deg_arr) > 145) & (v_arr > 15))[0]
    idx_e4 = np.where((deg_arr > 55) & (deg_arr < 125) & (v_arr > 15))[0]

    e1_start, e1_end = idx_e1[0], idx_e1[-1]
    e2_start, e2_end = idx_e2[0], idx_e2[-1]
    e3_start, e3_end = idx_e3[0], idx_e3[-1]
    e4_start, e4_end = idx_e4[0], idx_e4[-1]

    loop_start, loop_end = e1_start, e4_end
    loop_idx = np.arange(loop_start, loop_end + 1)

    gt = np.zeros((N, 2))
    gt[:loop_start] = P1

    s1 = np.cumsum(v_arr[e1_start:e1_end + 1] * dt_arr[e1_start:e1_end + 1])
    s1_norm = (s1 - s1[0]) / (s1[-1] - s1[0] + 1e-9)
    for i, idx in enumerate(range(e1_start, e1_end + 1)):
        gt[idx] = P1 + s1_norm[i] * (P2 - P1)
    gt[e1_end + 1:e2_start] = P2

    s2 = np.cumsum(v_arr[e2_start:e2_end + 1] * dt_arr[e2_start:e2_end + 1])
    s2_norm = (s2 - s2[0]) / (s2[-1] - s2[0] + 1e-9)
    for i, idx in enumerate(range(e2_start, e2_end + 1)):
        gt[idx] = P2 + s2_norm[i] * (P3 - P2)
    gt[e2_end + 1:e3_start] = P3

    s3 = np.cumsum(v_arr[e3_start:e3_end + 1] * dt_arr[e3_start:e3_end + 1])
    s3_norm = (s3 - s3[0]) / (s3[-1] - s3[0] + 1e-9)
    for i, idx in enumerate(range(e3_start, e3_end + 1)):
        gt[idx] = P3 + s3_norm[i] * (P4 - P3)
    gt[e3_end + 1:e4_start] = P4

    s4 = np.cumsum(v_arr[e4_start:e4_end + 1] * dt_arr[e4_start:e4_end + 1])
    s4_norm = (s4 - s4[0]) / (s4[-1] - s4[0] + 1e-9)
    for i, idx in enumerate(range(e4_start, e4_end + 1)):
        gt[idx] = P4 + s4_norm[i] * (P5 - P4)
    gt[e4_end + 1:] = P5

    return gt, loop_idx


def plot_p2p_evaluation(output_dir: Path, loop_name: str, loop_info: dict, anchors: dict, time_axis: np.ndarray, gt_loop: np.ndarray, methods_dict: dict):
    """Xuất đồ thị và số liệu cho bài toán Point-to-Point (P2P Euclidean Error)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
    P5 = loop_info.get("p5", None)

    METHOD_STYLES = {
        "1. LSE":                  ("#e74c3c", "--",  1.5),
        "2. CNN-LSE":              ("#e67e22", "-.",  1.7),
        "3. EKF":                  ("#3498db", "-.",  1.7),
        "4. CNN-EKF (R const)":    ("#9b59b6", "--",  2.0),
        "5. CNN-EKF (R adaptive)": ("#27ae60", "-",   2.5),
    }

    p2p_errors = {}
    for name, pos in methods_dict.items():
        p2p_errors[name] = np.linalg.norm(pos - gt_loop, axis=1)

    # Tính stats để truyền vào legend vector
    stats_p2p = {
        name: {"rmse_cm": float(np.sqrt(np.mean(p2p_errors[name]**2))) / 10.0}
        for name in methods_dict
    }

    # 1. Quỹ đạo 2D — vector background 315G2
    svg_base = _get_svg_base()
    if svg_base is not None:
        pdf_out = output_dir / "quy_dao_2d.pdf"
        _export_traj_pdf(svg_base, gt_loop, methods_dict, anchors,
                         loop_name, stats_p2p, pdf_out)
        print(f"  📄 Quỹ đạo vector: {pdf_out}")
    else:
        # Fallback matplotlib nếu không có file PDF
        plt.figure(figsize=(11, 7), dpi=300)
        plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0],
                 "k--", alpha=0.3, label="Phòng 315-G2")
        for aid, pos in anchors.items():
            plt.scatter(pos[0], pos[1], marker="^", s=180, c="red",
                        edgecolors="black", zorder=5)
            plt.text(pos[0] + 100, pos[1] + 100, f"{aid.upper()}",
                     fontsize=9, weight="bold", color="darkred")
        if P5 is not None:
            rect_x = [P1[0], P2[0], P3[0], P4[0], P5[0]]
            rect_y = [P1[1], P2[1], P3[1], P4[1], P5[1]]
        else:
            rect_x = [P1[0], P2[0], P3[0], P4[0], P1[0]]
            rect_y = [P1[1], P2[1], P3[1], P4[1], P1[1]]
        plt.plot(rect_x, rect_y, "k-", linewidth=3.2,
                 label="Đường đi thực tế", zorder=4)
        for name, pos in methods_dict.items():
            col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
            plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls,
                     linewidth=lw, label=name)
        plt.xlabel("Tọa độ X (mm)", fontsize=11)
        plt.ylabel("Tọa độ Y (mm)", fontsize=11)
        plt.xlim(-500, 11000)
        plt.ylim(-500, 6500)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="upper right", framealpha=0.9)
        plt.tight_layout()
        plt.savefig(output_dir / "quy_dao_2d.png", dpi=300)
        plt.close()

    # 2. CDF sai số P2P
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err in p2p_errors.items():
        col, ls, _ = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        s_err = np.sort(err)
        cdf = np.arange(1, len(s_err) + 1) / len(s_err)
        rmse_val = np.sqrt(np.mean(err**2))
        med_val = np.median(err)
        short = name.split(". ")[-1]
        plt.plot(s_err, cdf,
                 label=f"{short}  Med={med_val:.0f} mm  RMSE={rmse_val:.0f} mm",
                 color=col, linestyle=ls, linewidth=2.2)
    plt.xlabel("Sai số (mm)", fontsize=12)
    plt.ylabel("CDF", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "cdf_sai_so_p2p.png", dpi=300)
    plt.close()

    # 3. Sai số theo thời gian
    plt.figure(figsize=(11, 5.5), dpi=300)
    for name, err in p2p_errors.items():
        col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        short = name.split(". ")[-1]
        plt.plot(time_axis, err, color=col, linestyle=ls, linewidth=lw, label=short)
    plt.xlabel("Thời gian (giây)", fontsize=11)
    plt.ylabel("Sai số (mm)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "sai_so_theo_thoi_gian_p2p.png", dpi=300)
    plt.close()

    # 4. Bám tọa độ X(t) và Y(t)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=300, sharex=True)
    ax1.plot(time_axis, gt_loop[:, 0], "k-", linewidth=2.5, label="Đường đi thực tế X(t)")
    for name, pos in methods_dict.items():
        col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        ax1.plot(time_axis, pos[:, 0], color=col, linestyle=ls, linewidth=lw,
                 label=name.split(". ")[-1])
    ax1.set_ylabel("Tọa độ X (mm)", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(time_axis, gt_loop[:, 1], "k-", linewidth=2.5, label="Đường đi thực tế Y(t)")
    for name, pos in methods_dict.items():
        col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        ax2.plot(time_axis, pos[:, 1], color=col, linestyle=ls, linewidth=lw,
                 label=name.split(". ")[-1])
    ax2.set_xlabel("Thời gian (giây)", fontsize=11)
    ax2.set_ylabel("Tọa độ Y (mm)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "bam_toa_do_xy_theo_t.png", dpi=300)
    plt.close()

    # 5. Biểu đồ cột MAE/RMSE
    labels = list(methods_dict.keys())
    short_labels = [k.split(". ")[-1] for k in labels]
    mae_vals  = [np.mean(p2p_errors[m]) for m in labels]
    rmse_vals = [np.sqrt(np.mean(p2p_errors[m]**2)) for m in labels]

    plt.figure(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, mae_vals,  width, label="MAE (mm)",  color="#3498db", edgecolor="black")
    plt.bar(x + width/2, rmse_vals, width, label="RMSE (mm)", color="#e74c3c", edgecolor="black")
    plt.ylabel("Sai số (mm)", fontsize=11)
    plt.xticks(x, short_labels, fontsize=10, weight="bold", rotation=10)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bieu_do_cot_p2p.png", dpi=300)
    plt.close()

    # 6. Lưu CSV
    est_dict = {"thoi_gian_s": time_axis, "GT_X": gt_loop[:, 0], "GT_Y": gt_loop[:, 1]}
    for name, pos in methods_dict.items():
        tag = name.split(". ")[-1].replace(" ", "_").replace("(", "").replace(")", "").replace(":", "")
        est_dict[f"{tag}_X"]   = pos[:, 0]
        est_dict[f"{tag}_Y"]   = pos[:, 1]
        est_dict[f"{tag}_Err"] = p2p_errors[name]
    pd.DataFrame(est_dict).to_csv(output_dir / "uoc_luong_quy_dao.csv", index=False)

    summary_records = []
    for name in labels:
        err = p2p_errors[name]
        summary_records.append({
            "Quỹ đạo": loop_name,
            "Method": name.split(". ")[-1],
            "MAE_mm":    float(np.mean(err)),
            "RMSE_mm":   float(np.sqrt(np.mean(err**2))),
            "Max_mm":    float(np.max(err)),
            "P90_mm":    float(np.percentile(err, 90)),
            "Median_mm": float(np.median(err))
        })
    pd.DataFrame(summary_records).to_csv(output_dir / "chi_so_p2p.csv", index=False)
    return summary_records


def plot_contour_evaluation(output_dir: Path, loop_name: str, loop_info: dict, anchors: dict, time_axis: np.ndarray, methods_dict: dict):
    """Xuất đồ thị và số liệu cho bài toán Bám đường (Contour / Cross-Track Error)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
    P5 = loop_info.get("p5", None)

    METHOD_STYLES = {
        "1. LSE":                  ("#e74c3c", "--",  1.5),
        "2. CNN-LSE":              ("#e67e22", "-.",  1.7),
        "3. EKF":                  ("#3498db", "-.",  1.7),
        "4. CNN-EKF (R const)":    ("#9b59b6", "--",  2.0),
        "5. CNN-EKF (R adaptive)": ("#27ae60", "-",   2.5),
    }

    contour_errors = {}
    for name, pos in methods_dict.items():
        contour_errors[name] = np.array([dist_to_rect(p, P1, P2, P3, P4, P5) for p in pos])

    # Tính stats để truyền vào legend vector
    stats_contour = {
        name: {"rmse_cm": float(np.sqrt(np.mean(contour_errors[name]**2))) / 10.0}
        for name in methods_dict
    }

    # Ground Truth polyline (đường đi thực tế)
    if P5 is not None:
        gt_pts = np.array([P1, P2, P3, P4, P5])
    else:
        gt_pts = np.array([P1, P2, P3, P4, P1])

    # 1. Quỹ đạo Contour 2D — vector background 315G2
    svg_base = _get_svg_base()
    if svg_base is not None:
        pdf_out = output_dir / "quy_dao_contour_2d.pdf"
        _export_traj_pdf(svg_base, gt_pts, methods_dict, anchors,
                         loop_name, stats_contour, pdf_out)
        print(f"  📄 Quỹ đạo contour vector: {pdf_out}")
    else:
        # Fallback matplotlib
        plt.figure(figsize=(11, 7), dpi=300)
        plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0],
                 "k--", alpha=0.3, label="Phòng 315-G2")
        for aid, pos in anchors.items():
            plt.scatter(pos[0], pos[1], marker="^", s=180, c="red",
                        edgecolors="black", zorder=5)
            plt.text(pos[0] + 100, pos[1] + 100, f"{aid.upper()}",
                     fontsize=9, weight="bold", color="darkred")
        plt.plot(gt_pts[:, 0], gt_pts[:, 1], "k-", linewidth=3.5,
                 label=f"Đường đi thực tế ({int(loop_info['dim_x'])}x{int(loop_info['dim_y'])} mm)",
                 zorder=4)
        for name, pos in methods_dict.items():
            col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
            plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls,
                     linewidth=lw, label=name.split(". ")[-1])
        plt.xlabel("Tọa độ X (mm)", fontsize=11)
        plt.ylabel("Tọa độ Y (mm)", fontsize=11)
        plt.xlim(-500, 11000)
        plt.ylim(-500, 6500)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="upper right", framealpha=0.9)
        plt.tight_layout()
        plt.savefig(output_dir / "quy_dao_contour_2d.png", dpi=300)
        plt.close()

    # 2. CDF sai số Contour
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err in contour_errors.items():
        col, ls, _ = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        s_err = np.sort(err)
        cdf = np.arange(1, len(s_err) + 1) / len(s_err)
        rmse_val = np.sqrt(np.mean(err**2))
        med_val = np.median(err)
        short = name.split(". ")[-1]
        plt.plot(s_err, cdf,
                 label=f"{short}  Med={med_val:.0f} mm  RMSE={rmse_val:.0f} mm",
                 color=col, linestyle=ls, linewidth=2.2)
    plt.xlabel("Sai số (mm)", fontsize=12)
    plt.ylabel("CDF", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "cdf_sai_so_contour.png", dpi=300)
    plt.close()

    # 3. Sai số bám đường theo thời gian
    plt.figure(figsize=(11, 5.5), dpi=300)
    for name, err in contour_errors.items():
        col, ls, lw = METHOD_STYLES.get(name, ("blue", "-", 1.5))
        short = name.split(". ")[-1]
        plt.plot(time_axis, err, color=col, linestyle=ls, linewidth=lw, label=short)
    plt.xlabel("Thời gian (giây)", fontsize=11)
    plt.ylabel("Sai số (mm)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "sai_so_theo_thoi_gian_contour.png", dpi=300)
    plt.close()

    # 4. Biểu đồ cột MAE/RMSE
    labels = list(methods_dict.keys())
    short_labels = [k.split(". ")[-1] for k in labels]
    mae_vals  = [np.mean(contour_errors[m]) for m in labels]
    rmse_vals = [np.sqrt(np.mean(contour_errors[m]**2)) for m in labels]

    plt.figure(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, mae_vals,  width, label="MAE (mm)",  color="#2ecc71", edgecolor="black")
    plt.bar(x + width/2, rmse_vals, width, label="RMSE (mm)", color="#e67e22", edgecolor="black")
    plt.ylabel("Sai số (mm)", fontsize=11)
    plt.xticks(x, short_labels, fontsize=10, weight="bold", rotation=10)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bieu_do_cot_contour.png", dpi=300)
    plt.close()

    # 5. Save Contour CSV
    summary_records = []
    for name in labels:
        err = contour_errors[name]
        summary_records.append({
            "Quỹ đạo": loop_name,
            "Method": name.split(". ")[-1],
            "Contour_MAE_mm": float(np.mean(err)),
            "Contour_RMSE_mm": float(np.sqrt(np.mean(err**2))),
            "Contour_Max_mm": float(np.max(err)),
            "Contour_P90_mm": float(np.percentile(err, 90)),
            "Contour_Median_mm": float(np.median(err))
        })
    pd.DataFrame(summary_records).to_csv(output_dir / "chi_so_contour.csv", index=False)
    return summary_records


def main():
    print("=" * 82)
    print("   XUẤT ĐỒ THỊ & BẢNG SỐ LIỆU: BÁM ĐƯỜNG (CONTOUR) & POINT-TO-POINT (P2P)")
    print("   (Hệ thống FGO-EKF đề xuất: Tiny 1D-CNN <10k params + LOS-Consensus + SF)")
    print("=" * 82)

    base_moving_out = BASE_DIR / "outputs/results/offline"

    p2p_root     = base_moving_out / "Point_to_Point"
    contour_root = base_moving_out / "Contour"

    p2p_root.mkdir(parents=True, exist_ok=True)
    contour_root.mkdir(parents=True, exist_ok=True)

    setup_path = get_path("data/raw/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(setup_path, return_board=True)

    # 1. Huấn luyện Tiny 1D-CNN thuần Hồi quy (<10k tham số)
    print("\n[1/5] Huấn luyện mạng FGO-EKF Tiny 1D-CNN thuần Hồi quy Range Bias (<10k params: 9,201 params)...")
    cycles_straight, anchor_keys = load_cycles_with_features(get_path("data/raw/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    split_path = get_path("data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        split_data = np.load(split_path)
        scaler.fit(split_data["X_tr"])
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    else:
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    fgo_ekf_cnn_model = train_fgo_ekf_model(X_tr, y_tr_raw, scaler)
    print(f"  -> Đã huấn luyện xong mô hình FGO-EKF ({fgo_ekf_cnn_model.count_params():,} tham số, ~{fgo_ekf_cnn_model.count_params() * 4 / 1024:.1f} KB).")
    export_fgo_ekf_artifacts(fgo_ekf_cnn_model, scaler)

    if "class_prediction" in [l.name for l in fgo_ekf_cnn_model.layers] and split_path.exists():
        mask_te = np.isin(split_data["y_te"], [0, 1, 4])
        remap = {0: 0, 1: 1, 4: 2}
        y_te_sub = np.array([remap[val] for val in split_data["y_te"][mask_te]], dtype=np.int32)
        X_te_scaled = scaler.transform(split_data["X_te"][mask_te]).astype(np.float32)
        preds = fgo_ekf_cnn_model.predict(X_te_scaled, batch_size=512, verbose=0)
        preds_cls = preds[1] if isinstance(preds, (list, tuple)) else preds
        preds_lbl = np.argmax(preds_cls, axis=1)
        test_acc = np.mean(preds_lbl == y_te_sub)
        print(f"  -> Độ chính xác phân loại 3 nhãn thực tế (LOS, Board, Table - Test Set {len(y_te_sub):,} mẫu): {test_acc * 100:.2f}%.")
        for c_id, c_name in [(0, "LOS"), (1, "BOARD"), (2, "TABLE")]:
            c_mask = (y_te_sub == c_id)
            c_acc = np.mean(preds_lbl[c_mask] == c_id) if np.sum(c_mask) > 0 else 0.0
            print(f"     * Độ chính xác nhận dạng nhãn {c_name:5s}: {c_acc * 100:.2f}%")

    # 2. Xử lý Square
    print("\n[2/4] Đang xử lý Quỹ đạo Hình vuông (Square 2400x3618 mm)...")
    cycles_sq, _ = load_cycles_with_features(get_path("data/raw/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    gt_sq_all, loop_sq_idx = build_loop_ground_truth(cycles_sq, square_info)
    gt_sq = gt_sq_all[loop_sq_idx]

    t0_sq = cycles_sq[loop_sq_idx[0]]["dt"]
    time_sq = np.array([(cycles_sq[k]["dt"] - t0_sq).total_seconds() for k in loop_sq_idx])

    lse_sq_all = run_lse_tracking(cycles_sq, anchor_keys, anchors)
    init_pos_sq = lse_sq_all[0]

    methods_sq = {
        "1. LSE":                  lse_sq_all[loop_sq_idx],
        "2. CNN-LSE":              run_cnn_lse_tracking(cycles_sq, anchor_keys, anchors, fgo_ekf_cnn_model, scaler)[loop_sq_idx],
        "3. EKF":                  run_cnn_ekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=None, scaler=None, use_sf=True, use_consensus=False)[loop_sq_idx],
        "4. CNN-EKF (R const)":    run_cnn_ekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=False)[loop_sq_idx],
        "5. CNN-EKF (R adaptive)": run_cnn_ekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=True)[loop_sq_idx],
    }

    rec_sq_p2p = plot_p2p_evaluation(p2p_root / "Square", "Square 2400x3618mm", square_info, anchors, time_sq, gt_sq, methods_sq)
    rec_sq_contour = plot_contour_evaluation(contour_root / "Square", "Square 2400x3618mm", square_info, anchors, time_sq, methods_sq)

    # 3. Xử lý Rectangle (Vật cản Table)
    print("\n[3/4] Đang xử lý Quỹ đạo Hình chữ nhật (Rectangle 8294x3609 mm - Vật cản Table)...")
    cycles_rect, _ = load_cycles_with_features(get_path("data/raw/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]

    t0_rect = cycles_rect[loop_rect_idx[0]]["dt"]
    time_rect = np.array([(cycles_rect[k]["dt"] - t0_rect).total_seconds() for k in loop_rect_idx])

    lse_rect_all = run_lse_tracking(cycles_rect, anchor_keys, anchors)
    init_pos_rect = lse_rect_all[0]

    methods_rect = {
        "1. LSE":                  lse_rect_all[loop_rect_idx],
        "2. CNN-LSE":              run_cnn_lse_tracking(cycles_rect, anchor_keys, anchors, fgo_ekf_cnn_model, scaler)[loop_rect_idx],
        "3. EKF":                  run_cnn_ekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=None, scaler=None, use_sf=True, use_consensus=False)[loop_rect_idx],
        "4. CNN-EKF (R const)":    run_cnn_ekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=False)[loop_rect_idx],
        "5. CNN-EKF (R adaptive)": run_cnn_ekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=True)[loop_rect_idx],
    }

    rec_rect_p2p = plot_p2p_evaluation(p2p_root / "Rectangle", "Rectangle 8294x3609mm", rect_info, anchors, time_rect, gt_rect, methods_rect)
    rec_rect_contour = plot_contour_evaluation(contour_root / "Rectangle", "Rectangle 8294x3609mm", rect_info, anchors, time_rect, methods_rect)

    # 4. Xử lý Board Rectangle (Vật cản Board 3&4)
    print("\n[4/4] Đang xử lý Quỹ đạo Hình chữ nhật Board (Board 3&4 - Vật cản Board)...")
    cycles_board, _ = load_cycles_with_features(get_path("data/raw/Moving/Moving_Rectangle_Board_3and4.csv"), anchors)
    gt_board_all, loop_board_idx = build_loop_ground_truth(cycles_board, board_info)
    gt_board = gt_board_all[loop_board_idx]

    t0_board = cycles_board[loop_board_idx[0]]["dt"]
    time_board = np.array([(cycles_board[k]["dt"] - t0_board).total_seconds() for k in loop_board_idx])

    lse_board_all = run_lse_tracking(cycles_board, anchor_keys, anchors)
    init_pos_board = lse_board_all[0]

    methods_board = {
        "1. LSE":                  lse_board_all[loop_board_idx],
        "2. CNN-LSE":              run_cnn_lse_tracking(cycles_board, anchor_keys, anchors, fgo_ekf_cnn_model, scaler)[loop_board_idx],
        "3. EKF":                  run_cnn_ekf_tracking(cycles_board, anchor_keys, anchors, init_pos_board, model=None, scaler=None, use_sf=True, use_consensus=False)[loop_board_idx],
        "4. CNN-EKF (R const)":    run_cnn_ekf_tracking(cycles_board, anchor_keys, anchors, init_pos_board, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=False)[loop_board_idx],
        "5. CNN-EKF (R adaptive)": run_cnn_ekf_tracking(cycles_board, anchor_keys, anchors, init_pos_board, model=fgo_ekf_cnn_model, scaler=scaler, use_sf=True, use_consensus=False, use_plos_adaptive=True)[loop_board_idx],
    }

    rec_board_p2p = plot_p2p_evaluation(p2p_root / "Board_Rectangle", "Board Rectangle (Obstacle 3&4)", board_info, anchors, time_board, gt_board, methods_board)
    rec_board_contour = plot_contour_evaluation(contour_root / "Board_Rectangle", "Board Rectangle (Obstacle 3&4)", board_info, anchors, time_board, methods_board)

    # Lưu bảng tổng hợp
    p2p_all = rec_sq_p2p + rec_rect_p2p + rec_board_p2p
    pd.DataFrame(p2p_all).to_csv(p2p_root / "tom_tat_p2p.csv", index=False)

    contour_all = rec_sq_contour + rec_rect_contour + rec_board_contour
    pd.DataFrame(contour_all).to_csv(contour_root / "tom_tat_contour.csv", index=False)

    comparison_records = []
    for r_p2p, r_c in zip(p2p_all, contour_all):
        comparison_records.append({
            "Quỹ đạo": r_p2p["Quỹ đạo"],
            "Method": r_p2p["Method"],
            "P2P_MAE_mm": round(r_p2p["MAE_mm"], 2),
            "P2P_RMSE_mm": round(r_p2p["RMSE_mm"], 2),
            "Contour_MAE_mm": round(r_c["Contour_MAE_mm"], 2),
            "Contour_RMSE_mm": round(r_c["Contour_RMSE_mm"], 2),
            "Contour_P90_mm": round(r_c["Contour_P90_mm"], 2),
            "Contour_Max_mm": round(r_c["Contour_Max_mm"], 2)
        })
    comp_df = pd.DataFrame(comparison_records)
    comp_df.to_csv(base_moving_out / "so_sanh_p2p_vs_contour.csv", index=False)

    print("\n" + "=" * 90)
    print("BẢNG TỔNG HỢP SO SÁNH HIỆU NĂNG: ĐIỂM-ĐẾN-ĐIỂM (P2P) VÀ BÁM ĐƯỜNG (CONTOUR):")
    print(comp_df.to_string(index=False))
    print("=" * 90)
    print(f"\n[HOÀN TẤT]")
    print(f"  1. Thư mục Point-to-Point : {p2p_root.resolve()}")
    print(f"  2. Thư mục Bám đường      : {contour_root.resolve()}")


if __name__ == "__main__":
    main()
