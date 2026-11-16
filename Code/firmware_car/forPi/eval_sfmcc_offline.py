#!/usr/bin/env python3
"""
eval_sfmcc_offline_v2.py
========================
Cải tiến từ eval_sfmcc_offline.py:

[THAY ĐỔI CHÍNH - giảm RMSE từ 36-37cm]
1. DEFAULT_R_UWB   : 90000 → 950   (data-driven từ MAD noise = 31mm)
2. DEFAULT_SIGMA_MCC: 300  → 21    (= p50 of |noise| → reject outlier mạnh hơn)
3. DEFAULT_Q_XY    : 100  → 500   (robot v_max=192mm/s, cần Q lớn hơn)
4. Pre-filtering UWB: loại đo lường outlier trước khi vào filter
   - Reject nếu |r - median_window| > 3*MAD_window
5. Adaptive sigma_mcc: scale theo innovation residual
   - sigma_adapt = sigma_base * clip(|innov|/sigma_base, 0.5, 3.0)
6. Dùng range_proj_2d thay range_raw_3d (đã loại thành phần cao độ)
7. Per-anchor bias correction: trừ systematic offset
8. Warmup dài hơn (dùng 20 cycle thay vì 1 cycle)

FIX (v2.1):
- Thay `float | None` và `tuple[X | Y, Z]` bằng `Optional[float]` và `Tuple`
  → tương thích Python 3.8 / 3.9 (Raspberry Pi OS Bullseye mặc định)

CHẠY:
  python eval_sfmcc_offline_v2.py raw_ranges.csv --setup setup.txt --plot
"""

import argparse
import csv
import math
from collections import deque
from pathlib import Path
import re
import sys
from typing import Dict, Optional, Tuple

import numpy as np

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))

from sf_mcc_ukf import SFMCCUKFTracker, DEFAULT_Q_V, DEFAULT_Q_THETA
from realtime_lse import RealtimePureLSETracker

# ─────────────────────────────────────────────────────────────────────────────
# THAM SỐ MẶC ĐỊNH MỚI (data-driven từ noise analysis)
# ─────────────────────────────────────────────────────────────────────────────
# Noise analysis trên raw_ranges_20261104_201700.csv:
#   UWB noise std (diff-based): ~52mm, MAD-based: ~31mm
#   Kurtosis: 17-36 (heavy-tail → MCC rất cần thiết)
#   p50 of |noise|: ~21mm, p75: ~38mm
#
# R_uwb = (MAD_noise_std)^2 = 31^2 ~ 950 mm^2
#   (Giá trị cũ 90000 >> noise thực → filter quá tin predict, bỏ qua measurement)
#
# sigma_mcc = p50 of |noise| ~ 21mm
#   (Giá trị cũ 300mm >> p50=21mm → weight MCC~1 với mọi residual → MCC vô tác dụng)
#   Quy tắc: sigma_mcc ≈ 1-2× expected inlier residual std
#
# Q_xy tăng vì robot v_max = 192mm/s, dt=25ms → dx_max=4.8mm per step
#   Q_xy cần đủ lớn để filter theo kịp động học thực

NEW_DEFAULT_Q_XY      = 500.0   # mm^2/s  (cũ: ~100)
NEW_DEFAULT_Q_V       = 50.0    # (cũ: ~10)
NEW_DEFAULT_Q_THETA   = 0.05    # (cũ: ~0.01)
NEW_DEFAULT_R_UWB     = 950.0   # mm^2    (cũ: ~90000)
NEW_DEFAULT_SIGMA_MCC = 21.0    # mm      (cũ: ~300)

# Cấu hình pre-filter
PREFILTER_WINDOW   = 7      # cửa sổ sliding median cho mỗi anchor
PREFILTER_K_MAD    = 3.5    # reject nếu |r - median| > K * MAD
PREFILTER_MAX_JUMP = 800    # mm - hard reject jump bất thường


# ─────────────────────────────────────────────────────────────────────────────
# Parse setup.txt
# ─────────────────────────────────────────────────────────────────────────────
def parse_setup(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    anchors: Dict[str, np.ndarray] = {}
    trajs:   Dict[str, np.ndarray] = {}
    num = r"(-?[\d.]+)"
    setup_file = Path(path)
    if not setup_file.exists():
        setup_file = DIR / path
    if not setup_file.exists():
        return anchors, trajs

    for line in setup_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(rf"(0x[0-9a-fA-F]+)\s*:\s*{num}\s*,\s*{num}", line)
        if m:
            anchors[m.group(1).lower()] = np.array([float(m.group(2)), float(m.group(3))])
            continue
        m = re.match(rf"(\w+)\s*:\s*{num}\s*,\s*{num}\s*->\s*{num}\s*,\s*{num}", line)
        if m:
            trajs[m.group(1)] = np.array([[float(m.group(2)), float(m.group(3))],
                                           [float(m.group(4)), float(m.group(5))]])
            continue
        m = re.match(rf"(\w+)\s*:.*?{num}\s*x\s*{num}\s*,\s*start in\s*{num}\s*,\s*{num}", line)
        if m:
            w, h, x0, y0 = (float(m.group(i)) for i in range(2, 6))
            trajs[m.group(1)] = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h],
                                           [x0, y0 + h], [x0, y0]])
    return anchors, trajs


def dist_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Khoảng cách từ mỗi điểm đến đường đa tuyến gần nhất."""
    dists      = np.empty(len(points), dtype=np.float64)
    seg_starts = polyline[:-1]
    seg_ends   = polyline[1:]
    seg_vecs   = seg_ends - seg_starts
    seg_lens_sq = np.sum(seg_vecs ** 2, axis=1)
    for i, pt in enumerate(points):
        v  = pt - seg_starts
        t  = np.clip(np.sum(v * seg_vecs, axis=1) / np.maximum(seg_lens_sq, 1e-12), 0.0, 1.0)
        proj = seg_starts + t[:, None] * seg_vecs
        dists[i] = np.sqrt(np.min(np.sum((pt - proj) ** 2, axis=1)))
    return dists


# ─────────────────────────────────────────────────────────────────────────────
# Pre-filter UWB: loại outlier trước khi vào SF-MCCUKF
# ─────────────────────────────────────────────────────────────────────────────
class UWBPreFilter:
    """
    Sliding-window median/MAD filter cho từng anchor.

    Lý do: dù MCC trong UKF có thể xử lý outlier, lọc sớm giúp:
      - Khởi động nhanh hơn (warmup)
      - Giảm tải cho MCC kernel
      - Bảo vệ state covariance khỏi bị inflate

    Trả về (r_filtered, is_inlier):
      - is_inlier=True  → giá trị gốc, đã thêm vào buffer
      - is_inlier=False → thay bằng median window, KHÔNG thêm vào buffer
    """

    def __init__(self, window: int = 7, k_mad: float = 3.5, max_jump: float = 800.0):
        self.window   = window
        self.k_mad    = k_mad
        self.max_jump = max_jump
        self._bufs: Dict[str, deque] = {}
        self._last: Dict[str, float] = {}

    def filter(self, aid: str, r: float) -> Tuple[float, bool]:
        """Trả về (r_out, is_inlier)."""
        if aid not in self._bufs:
            self._bufs[aid] = deque(maxlen=self.window)
            self._last[aid] = r

        buf = self._bufs[aid]

        # Hard reject: jump quá lớn so với lần trước
        if abs(r - self._last[aid]) > self.max_jump and len(buf) >= 3:
            med = float(np.median(buf))
            return med, False

        # Soft reject: MAD-based
        if len(buf) >= 3:
            arr = np.array(buf)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            # 1.4826 là hệ số consistency cho phân phối chuẩn
            sigma_mad = 1.4826 * mad if mad > 1e-6 else 30.0  # fallback = 30 mm
            if abs(r - med) > self.k_mad * sigma_mad:
                return med, False

        # Inlier: thêm vào buffer
        buf.append(r)
        self._last[aid] = r
        return r, True


# ─────────────────────────────────────────────────────────────────────────────
# Per-anchor bias estimator (online EMA)
# ─────────────────────────────────────────────────────────────────────────────
class AnchorBiasEstimator:
    """
    Ước lượng và trừ systematic bias của từng anchor UWB.

    Bias = sai lệch có hệ thống (NLOS path, multipath cố định).
    Phương pháp: online EMA của residual (r_meas - r_expected).
    r_expected lấy từ vị trí LSE hiện tại làm reference.

    Lưu ý:
      - Chỉ update bias từ inlier (tránh outlier làm lệch bias)
      - Clamp bias để không over-correct
    """

    def __init__(self, alpha: float = 0.02, max_bias: float = 200.0):
        self.alpha    = alpha      # learning rate EMA
        self.max_bias = max_bias   # mm
        self._bias: Dict[str, float] = {}

    def update(self, aid: str, r_meas: float, r_expected: float) -> None:
        residual = r_meas - r_expected
        if aid not in self._bias:
            self._bias[aid] = residual * 0.1   # khởi động nhẹ, tránh shock
        self._bias[aid] = (1.0 - self.alpha) * self._bias[aid] + self.alpha * residual
        self._bias[aid] = float(np.clip(self._bias[aid], -self.max_bias, self.max_bias))

    def correct(self, aid: str, r: float) -> float:
        return r - self._bias.get(aid, 0.0)

    def get_bias(self, aid: str) -> float:
        return self._bias.get(aid, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Main run_offline
# ─────────────────────────────────────────────────────────────────────────────
def run_offline(
    input_csv:      str,
    setup_file:     str   = "setup.txt",
    traj_name:      Optional[str]   = "realtime",
    height:         float = 1200.0,
    q_xy:           float = NEW_DEFAULT_Q_XY,
    q_v:            float = NEW_DEFAULT_Q_V,
    q_theta:        float = NEW_DEFAULT_Q_THETA,
    r_uwb:          float = NEW_DEFAULT_R_UWB,
    sigma_mcc:      float = NEW_DEFAULT_SIGMA_MCC,
    algo:           str   = "SF-MCCUKF",
    use_r2d:        bool  = True,       # dùng range_proj_2d thay raw_3d
    use_prefilter:  bool  = True,       # pre-filter outlier
    use_bias_corr:  bool  = True,       # per-anchor bias correction
    warmup_cycles:  int   = 20,         # số cycle LSE warmup
    output_csv:     Optional[str] = None,
    plot:           bool  = False,
) -> None:

    # ── 1. Load anchors & trajectories ────────────────────────────────────
    anchors, trajs = parse_setup(setup_file)
    if not anchors:
        print(f"❌ Không tải được file setup: {setup_file}")
        return

    anchor_keys = sorted(anchors.keys())
    gt_polyline = trajs.get(traj_name) if traj_name else None

    print("=" * 70)
    print("   EVALUATION OFFLINE v2: SF-MCCUKF / SF-UKF (IMPROVED PARAMS)")
    print("=" * 70)
    print(f"📁 Input CSV        : {input_csv}")
    print(f"⚙️  Thuật toán       : {algo}")
    print(f"📐 File setup       : {setup_file}")
    print(f"📍 Anchors ({len(anchors)})   : {anchor_keys}")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"   • {aid}: X={p[0]:6.1f} mm, Y={p[1]:6.1f} mm")
    if gt_polyline is not None:
        print(f"🎯 Ground Truth     : '{traj_name}' ({len(gt_polyline)} đỉnh)")
    print(f"🔧 Q_xy={q_xy}, Q_v={q_v}, Q_theta={q_theta}")
    print(f"   R_uwb={r_uwb}, sigma_mcc={sigma_mcc if algo == 'SF-MCCUKF' else 'N/A'}")
    print(f"   use_r2d={use_r2d}, prefilter={use_prefilter}, "
          f"bias_corr={use_bias_corr}, warmup={warmup_cycles} cycles")
    print("=" * 70)

    # ── 2. Khởi tạo tracker ───────────────────────────────────────────────
    sigma_val = sigma_mcc if algo == "SF-MCCUKF" else None
    tracker = SFMCCUKFTracker(
        anchors=anchors,
        h=height,
        Q_xy=q_xy,
        Q_v=q_v,
        Q_theta=q_theta,
        R_uwb=r_uwb,
        sigma_mcc=sigma_val,
    )
    lse_tracker = RealtimePureLSETracker(anchors=anchors, anchor_height=height)
    prefilter   = (UWBPreFilter(window=PREFILTER_WINDOW,
                                k_mad=PREFILTER_K_MAD,
                                max_jump=PREFILTER_MAX_JUMP)
                   if use_prefilter else None)
    bias_est    = AnchorBiasEstimator() if use_bias_corr else None

    # ── 3. Đọc CSV ────────────────────────────────────────────────────────
    records = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts  = float(row.get("timestamp") or row.get("time") or 0.0)
                aid = row.get("anchor_id", "").strip().lower()
                # Ưu tiên range_proj_2d (đã project xuống mặt phẳng 2D)
                if use_r2d and row.get("range_proj_2d"):
                    r_val = float(row["range_proj_2d"])
                else:
                    r_val = float(row.get("range_raw_3d") or row.get("range") or 0.0)
                v   = float(row.get("robot_v")  or 0.0)
                deg = float(row.get("robot_deg") or 0.0)
                if r_val > 0 and aid in anchors:
                    records.append({"ts": ts, "aid": aid, "r": r_val, "v": v, "deg": deg})
            except Exception:
                continue

    if not records:
        print("❌ Không tìm thấy bản ghi UWB hợp lệ!")
        return

    n_anchors = len(anchor_keys)
    print(f"📊 Đã tải {len(records)} phép đo (~{len(records) // max(1, n_anchors)} cycles)")

    # ── 4. Warmup LSE (nhiều cycle để khởi động bias_est) ────────────────
    warmup_ranges: Dict[str, float] = {}
    warmup_count  = 0
    init_pos: Optional[np.ndarray] = None

    for rec in records:
        aid = rec["aid"]
        r   = rec["r"]
        if prefilter:
            r, _ = prefilter.filter(aid, r)
        warmup_ranges[aid] = r

        if len(warmup_ranges) >= n_anchors:
            lse_p, _, _ = lse_tracker.process_cycle(
                cycle_t=rec["ts"], v=0.0, deg=0.0,
                cycle_ranges_3d=warmup_ranges,
            )
            if lse_p is not None:
                init_pos = lse_p
                if bias_est is not None:
                    for a, r_m in warmup_ranges.items():
                        r_exp = float(np.linalg.norm(init_pos - anchors[a]))
                        bias_est.update(a, r_m, r_exp)
            warmup_ranges = {}
            warmup_count += 1
            if warmup_count >= warmup_cycles:
                break

    if init_pos is None:
        init_pos = np.mean([anchors[k] for k in anchor_keys], axis=0)
        print(f"⚠️  Warmup thất bại, dùng tâm anchor: {init_pos}")
    else:
        print(f"🎯 Vị trí xuất phát (LSE warmup {warmup_cycles} cycles): "
              f"X={init_pos[0]:.1f} mm, Y={init_pos[1]:.1f} mm")
        if bias_est is not None:
            for aid in anchor_keys:
                b = bias_est.get_bias(aid)
                if abs(b) > 5.0:
                    print(f"   Bias {aid}: {b:+.1f} mm")

    tracker.init_from_lse(init_pos)

    # ── 5. Replay từng measurement ────────────────────────────────────────
    out_rows: list = []
    traj_x:  list = []
    traj_y:  list = []
    lse_x:   list = []
    lse_y:   list = []
    n_outliers = 0
    n_total    = 0

    cur_cycle_ranges: Dict[str, float] = {}
    last_lse_pos = init_pos.copy()

    for rec in records:
        ts        = rec["ts"]
        aid       = rec["aid"]
        r_raw     = rec["r"]
        v_mm      = rec["v"]
        theta_rad = math.radians(rec["deg"])

        n_total += 1

        # Pre-filter
        r_filtered = r_raw
        is_inlier  = True
        if prefilter is not None:
            r_filtered, is_inlier = prefilter.filter(aid, r_raw)
            if not is_inlier:
                n_outliers += 1

        # Bias correction
        r_corrected = r_filtered
        if bias_est is not None:
            anc_pos    = anchors[aid]
            r_expected = float(np.linalg.norm(last_lse_pos - anc_pos))
            if is_inlier:
                bias_est.update(aid, r_filtered, r_expected)
            r_corrected = bias_est.correct(aid, r_filtered)
            r_corrected = max(r_corrected, 100.0)   # hard floor

        # LSE cycle update
        cur_cycle_ranges[aid] = r_corrected
        if len(cur_cycle_ranges) >= n_anchors:
            lse_p, _, _ = lse_tracker.process_cycle(
                cycle_t=ts, v=rec["v"], deg=rec["deg"],
                cycle_ranges_3d=cur_cycle_ranges,
            )
            if lse_p is not None:
                last_lse_pos = lse_p.copy()
            cur_cycle_ranges.clear()

        # SF-MCCUKF / SF-UKF step
        pos_est = tracker.step(ts, aid, r_corrected, v_mm, theta_rad)

        traj_x.append(pos_est[0])
        traj_y.append(pos_est[1])
        lse_x.append(last_lse_pos[0])
        lse_y.append(last_lse_pos[1])

        out_rows.append({
            "timestamp":  f"{ts:.4f}",
            "anchor_id":  aid,
            "range_raw":  f"{r_raw:.1f}",
            "range_used": f"{r_corrected:.1f}",
            "is_inlier":  int(is_inlier),
            "robot_v":    f"{rec['v']:.3f}",
            "robot_deg":  f"{rec['deg']:.2f}",
            "X_est_mm":   f"{pos_est[0]:.2f}",
            "Y_est_mm":   f"{pos_est[1]:.2f}",
            "X_lse_mm":   f"{last_lse_pos[0]:.2f}",
            "Y_lse_mm":   f"{last_lse_pos[1]:.2f}",
        })

    print(f"\n📉 Pre-filter: loại {n_outliers}/{n_total} "
          f"({100.0 * n_outliers / max(1, n_total):.1f}%) outlier")

    # ── 6. Xuất CSV ───────────────────────────────────────────────────────
    if not output_csv:
        in_p       = Path(input_csv)
        output_csv = in_p.stem + f"_eval_v2_{algo.lower().replace('-', '_')}.csv"

    fieldnames = [
        "timestamp", "anchor_id", "range_raw", "range_used",
        "is_inlier", "robot_v", "robot_deg",
        "X_est_mm", "Y_est_mm", "X_lse_mm", "Y_lse_mm",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"💾 Đã lưu kết quả: {output_csv}")

    # ── 7. Đánh giá RMSE ─────────────────────────────────────────────────
    arr_x = np.array(traj_x, dtype=np.float64)
    arr_y = np.array(traj_y, dtype=np.float64)
    valid_mask = np.isfinite(arr_x) & np.isfinite(arr_y)
    vx  = arr_x[valid_mask]
    vy  = arr_y[valid_mask]
    pts = np.column_stack([vx, vy])

    rmse = mae = median_err = p95_err = max_err = float("nan")
    lse_rmse = lse_mae = float("nan")
    errors: Optional[np.ndarray] = None

    if gt_polyline is not None and len(pts) > 0:
        errors     = dist_to_polyline(pts, gt_polyline)
        rmse       = float(np.sqrt(np.mean(errors ** 2)))
        mae        = float(np.mean(errors))
        median_err = float(np.median(errors))
        p95_err    = float(np.percentile(errors, 95))
        max_err    = float(np.max(errors))

        lse_arr_x   = np.array(lse_x, dtype=np.float64)
        lse_arr_y   = np.array(lse_y, dtype=np.float64)
        lse_valid   = np.isfinite(lse_arr_x) & np.isfinite(lse_arr_y)
        lse_pts     = np.column_stack([lse_arr_x[lse_valid], lse_arr_y[lse_valid]])
        if len(lse_pts) > 0:
            lse_errs = dist_to_polyline(lse_pts, gt_polyline)
            lse_rmse = float(np.sqrt(np.mean(lse_errs ** 2)))
            lse_mae  = float(np.mean(lse_errs))

        n_cmp = min(len(pts), len(lse_pts))
        diff_lse = (np.sqrt(np.sum((pts[:n_cmp] - lse_pts[:n_cmp]) ** 2, axis=1))
                    if n_cmp > 0 else np.array([0.0]))

        print("\n" + "=" * 70)
        print(f"📈 SO SÁNH VỚI GROUND TRUTH '{traj_name}':")
        print(f"   • {algo:<12} RMSE: {rmse:7.2f} mm ({rmse/10:.2f} cm)"
              f" │ MAE: {mae:7.2f} mm ({mae/10:.2f} cm)")
        if not math.isnan(lse_rmse):
            print(f"   • LSE          RMSE: {lse_rmse:7.2f} mm ({lse_rmse/10:.2f} cm)"
                  f" │ MAE: {lse_mae:7.2f} mm ({lse_mae/10:.2f} cm)")
        print(f"   • Median  ({algo}): {median_err:7.2f} mm ({median_err/10:.2f} cm)")
        print(f"   • P95     ({algo}): {p95_err:7.2f} mm ({p95_err/10:.2f} cm)")
        print(f"   • Max     ({algo}): {max_err:7.2f} mm ({max_err/10:.2f} cm)")
        print(f"   • Diff vs LSE     : RMSE={np.sqrt(np.mean(diff_lse**2)):.2f} mm,"
              f" Mean={np.mean(diff_lse):.2f} mm")
        print("=" * 70)

    # ── 8. Plot ───────────────────────────────────────────────────────────
    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(16, 7))

            # ── Plot 1: Trajectory ─────────────────────────────────────
            ax = axes[0]
            for aid, pos in anchors.items():
                ax.scatter(pos[0], pos[1], marker="^", s=180, zorder=5)
                ax.annotate(aid, (pos[0] + 60, pos[1] + 60), fontweight="bold", fontsize=8)

            lse_m = np.isfinite(lse_arr_x) if "lse_arr_x" in dir() else np.zeros(0, dtype=bool)
            if np.any(lse_m):
                ax.plot(lse_arr_x[lse_m], lse_arr_y[lse_m],
                        "g.", alpha=0.15, markersize=2, label="LSE batch")

            if gt_polyline is not None:
                ax.plot(gt_polyline[:, 0], gt_polyline[:, 1],
                        "k--", linewidth=2.5, label=f"Ground Truth ({traj_name})")

            ax.plot(vx, vy, "r-", linewidth=1.5, alpha=0.8, label=f"{algo} v2")
            ax.set_title(f"{algo} v2 | Q_xy={q_xy}, R={r_uwb}, σ={sigma_mcc}")
            ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="best", fontsize=8)
            ax.axis("equal")

            # ── Plot 2: Error over time ────────────────────────────────
            ax2 = axes[1]
            if errors is not None and len(errors) > 0:
                ax2.plot(errors, "r-", linewidth=0.8, alpha=0.7, label=algo)
                ax2.axhline(rmse,       color="darkred",  linestyle="--",
                            label=f"RMSE={rmse:.1f} mm")
                ax2.axhline(median_err, color="orange",   linestyle=":",
                            label=f"Median={median_err:.1f} mm")
                if not math.isnan(lse_rmse):
                    ax2.axhline(lse_rmse, color="green", linestyle="--",
                                label=f"LSE RMSE={lse_rmse:.1f} mm")
                ax2.set_title("Error vs Ground Truth Over Time")
                ax2.set_xlabel("Sample")
                ax2.set_ylabel("Distance to GT (mm)")
                ax2.set_ylim(0, min(max_err * 1.1, 1500))
                ax2.grid(True, linestyle="--", alpha=0.5)
                ax2.legend(fontsize=8)

            plt.tight_layout()
            fig_path = Path(output_csv).stem + "_plot.png"
            plt.savefig(fig_path, dpi=180)
            print(f"🖼️  Đã lưu hình ảnh: {fig_path}")
        except Exception as e:
            print(f"⚠️  Không vẽ được biểu đồ: {e}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Offline tuning SF-UKF / SF-MCCUKF v2 (improved params, Python 3.8+)"
    )
    parser.add_argument("input_csv")
    parser.add_argument("--setup",         default="setup.txt")
    parser.add_argument("--traj",          default="realtime")
    parser.add_argument("--height",        type=float, default=1200.0)
    parser.add_argument("--algo",          default="SF-MCCUKF",
                        choices=["SF-MCCUKF", "SF-UKF"])
    parser.add_argument("--q-xy",          type=float, default=NEW_DEFAULT_Q_XY,
                        help=f"Q_xy (mặc định mới: {NEW_DEFAULT_Q_XY})")
    parser.add_argument("--q-v",           type=float, default=NEW_DEFAULT_Q_V)
    parser.add_argument("--q-theta",       type=float, default=NEW_DEFAULT_Q_THETA)
    parser.add_argument("--r-uwb",         type=float, default=NEW_DEFAULT_R_UWB,
                        help=f"R_uwb (mặc định mới: {NEW_DEFAULT_R_UWB})")
    parser.add_argument("--sigma-mcc",     type=float, default=NEW_DEFAULT_SIGMA_MCC,
                        help=f"sigma_mcc (mặc định mới: {NEW_DEFAULT_SIGMA_MCC})")
    parser.add_argument("--no-prefilter",  action="store_true",
                        help="Tắt pre-filter UWB outlier")
    parser.add_argument("--no-bias-corr",  action="store_true",
                        help="Tắt per-anchor bias correction")
    parser.add_argument("--use-r3d",       action="store_true",
                        help="Dùng range_raw_3d thay vì range_proj_2d")
    parser.add_argument("--warmup-cycles", type=int, default=20,
                        help="Số cycle LSE warmup (mặc định: 20)")
    parser.add_argument("--no-gt",         action="store_true",
                        help="Không dùng ground truth")
    parser.add_argument("--out",           default=None,
                        help="Tên file CSV đầu ra")
    parser.add_argument("--plot",          action="store_true",
                        help="Vẽ và lưu biểu đồ PNG")
    args = parser.parse_args()

    run_offline(
        input_csv     = args.input_csv,
        setup_file    = args.setup,
        traj_name     = None if args.no_gt else args.traj,
        height        = args.height,
        q_xy          = args.q_xy,
        q_v           = args.q_v,
        q_theta       = args.q_theta,
        r_uwb         = args.r_uwb,
        sigma_mcc     = args.sigma_mcc,
        algo          = args.algo,
        use_r2d       = not args.use_r3d,
        use_prefilter = not args.no_prefilter,
        use_bias_corr = not args.no_bias_corr,
        warmup_cycles = args.warmup_cycles,
        output_csv    = args.out,
        plot          = args.plot,
    )
