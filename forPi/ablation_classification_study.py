#!/usr/bin/env python3
"""
ablation_classification_study.py
================================
Chương trình thực hiện Ablation Study bóc tách đóng góp của nhánh Phân loại (Classification Head)
trong hệ thống định vị thời gian thực UWB / Robot Odometry (CNN-EKF):

Khảo sát 5 mức độ bóc tách:
  1. Baseline LSE Thô       : Định vị hình học thuần túy (No AI, No EKF).
  2. Baseline SF-EKF Thô   : Bộ lọc phối hợp UWB thô + Odometry (No AI).
  3. CNN-LSE               : Bù sai số cự ly AI (Regression only, No EKF).
  4. CNN-EKF (Không Classify): Chỉ bù bias cự ly (Regression Only), gamma_LOS = 1.0 (No NLOS weight).
  5. CNN-EKF (Có Classify)  : Đề xuất Dual-Task (Bias Regression + NLOS Classification Adaptive Variance).

Hỗ trợ:
  - Chạy trên file thực nghiệm mới nhất (HCN_combo6.csv) hoặc bất kỳ file nào trong Data/Moving/.
  - Tự động nạp TinyCNNNumpyEngine nếu file chứa CIR thô chưa có bias/p_los.
  - Phân tích toàn diện: Toàn bộ hành trình, từng cạnh thẳng, và các đoạn xoay góc cua.
  - Tự động lưu bảng kết quả ra file CSV chuẩn phục vụ KLTN.
"""

import os, sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Đường dẫn thư mục forPi
FORPI_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FORPI_DIR))

import uwb_common
from uwb_common import TinyCNNNumpyEngine, resolve_file

DEFAULT_ANCHORS = {
    "0x1001": np.array([0.0, 0.0]),
    "0x1002": np.array([0.0, 5909.0]),
    "0x1003": np.array([10236.0, 5909.0]),
    "0x1004": np.array([10236.0, 0.0])
}
ANCHOR_KEYS = sorted(list(DEFAULT_ANCHORS.keys()))

def dist_to_segment(p, a, b):
    ab = b - a
    ab_sq = np.dot(ab, ab)
    if ab_sq < 1e-9:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))

def calc_errors_rect(pts, P1, P2, P3, P4):
    errs = []
    for p in pts:
        d1 = dist_to_segment(p, P1, P2)
        d2 = dist_to_segment(p, P2, P3)
        d3 = dist_to_segment(p, P3, P4)
        d4 = dist_to_segment(p, P4, P1)
        errs.append(min(d1, d2, d3, d4))
    return np.array(errs, dtype=np.float64)

def compute_stats(errs, name, latency_ms=None):
    return {
        "Phương pháp / Cấu hình": name,
        "RMSE (mm)": float(np.sqrt(np.mean(errs**2))),
        "MAE (mm)": float(np.mean(errs)),
        "Median P50 (mm)": float(np.median(errs)),
        "P90 (mm)": float(np.percentile(errs, 90)),
        "P95 (mm)": float(np.percentile(errs, 95)),
        "Max (mm)": float(np.max(errs)),
        "STD (mm)": float(np.std(errs)),
        "Thời gian/chu kỳ (ms)": float(latency_ms) if latency_ms is not None else 0.0
    }

class CNNEKFAblationTracker:
    def __init__(self, anchors, anchor_height=1200.0, use_classification=True, gamma_mode='soft'):
        self.anchors = {k.lower(): np.array(v, dtype=np.float64) for k, v in anchors.items()}
        self.anchor_keys = sorted(list(self.anchors.keys()))
        self.anchor_height = float(anchor_height)
        self.use_classification = bool(use_classification)
        self.gamma_mode = gamma_mode

        self.state = np.zeros(2, dtype=np.float64)
        self.P = np.eye(2, dtype=np.float64) * 200.0
        self.Q_base = np.eye(2, dtype=np.float64) * (20.0 ** 2)
        self.R_base = 120.0 ** 2

        self.initialized = False
        self.last_ts = None

    def initialize(self, init_pos, timestamp=None):
        self.state = np.array(init_pos, dtype=np.float64).copy()
        self.P = np.eye(2) * 200.0
        self.last_ts = timestamp if timestamp is not None else time.time()
        self.initialized = True

    def project_3d_to_2d(self, r_3d: float) -> float:
        r2d_sq = float(r_3d) ** 2 - self.anchor_height ** 2
        return float(np.sqrt(max(10.0, r2d_sq)))

    def predict(self, v, deg, now=None):
        if now is None:
            now = time.time()
        dt = np.clip(now - self.last_ts, 0.005, 0.5) if self.last_ts else 0.05
        self.last_ts = now

        if v is not None and deg is not None and abs(v) > 0.05:
            theta = -np.radians(deg)
            dx = v * np.cos(theta) * dt
            dy = v * np.sin(theta) * dt
            self.state = self.state + np.array([dx, dy])
            v_scale = 1.0 + (v / 100.0) ** 2
            Q_k = self.Q_base * v_scale * (dt / 0.05)
        else:
            Q_k = self.Q_base * 4.0 * (dt / 0.05)

        self.P = self.P + Q_k
        return self.state.copy(), self.P.copy()

    def update_sequential(self, corr_ranges_2d, plos_dict, gdop):
        chi2_thresh = 3.841
        c_weights = {}

        # 1. Tính trọng số kiểm định độ dư (NIS Gating)
        for aid in self.anchor_keys:
            if aid not in corr_ranges_2d:
                continue
            r_corr = corr_ranges_2d[aid]
            pa = self.anchors[aid]
            diff = self.state - pa
            d = float(np.linalg.norm(diff))
            if d < 1e-4:
                c_weights[aid] = 1.0
                continue
            H = (diff / d).reshape(1, 2)
            y_res = r_corr - d
            S_sc = float((H @ self.P @ H.T + self.R_base)[0, 0])
            nis = (y_res ** 2) / max(1e-4, S_sc)
            c_factor = 1.0 if nis <= chi2_thresh else (chi2_thresh / nis)
            c_weights[aid] = float(np.clip(c_factor, 0.02, 1.0))

        # 2. Sắp xếp thứ tự cập nhật ưu tiên anchor tin cậy
        if self.use_classification:
            sorted_aids = sorted([a for a in self.anchor_keys if a in corr_ranges_2d],
                                 key=lambda a: (plos_dict.get(a, 0.5), c_weights.get(a, 0.5)), reverse=True)
        else:
            sorted_aids = sorted([a for a in self.anchor_keys if a in corr_ranges_2d],
                                 key=lambda a: c_weights.get(a, 0.5), reverse=True)

        for aid in sorted_aids:
            pa = self.anchors[aid]
            diff = self.state - pa
            d = float(np.linalg.norm(diff))
            if d < 1e-4:
                continue

            H = (diff / d).reshape(1, 2)
            z = corr_ranges_2d[aid]
            y_res = z - d

            # 3. Tính hệ số tỷ lệ phương sai đo R_k
            c_factor = c_weights.get(aid, 1.0)
            gamma_nis = 1.0 / max(0.02, c_factor)

            if self.use_classification:
                p_los = float(plos_dict.get(aid, 0.5))
                if self.gamma_mode == 'soft':
                    gamma_los = 1.0 + 3.0 * (1.0 - p_los)
                elif self.gamma_mode == 'quadratic':
                    gamma_los = 1.0 / (max(0.25, p_los) ** 2)
                else:
                    gamma_los = 1.0 / max(0.2, p_los)
            else:
                gamma_los = 1.0  # Không có Classification Head

            R_k = self.R_base * gamma_los * gamma_nis

            S = H @ self.P @ H.T + R_k
            K = self.P @ H.T / max(1e-4, S[0, 0])

            self.state = self.state + (K * y_res).flatten()
            self.P = (np.eye(2) - K @ H) @ self.P

        return self.state.copy()

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d, cycle_biases, cycle_plos):
        raw_ranges_2d = {}
        corr_ranges_2d = {}
        for aid in self.anchor_keys:
            if aid not in cycle_ranges_3d:
                continue
            r3d = cycle_ranges_3d[aid]
            r2d = self.project_3d_to_2d(r3d)
            raw_ranges_2d[aid] = r2d
            b_hat = cycle_biases.get(aid, 0.0)
            corr_ranges_2d[aid] = max(10.0, r2d - b_hat)

        pos_lse = uwb_common.solve_lse_full(self.anchor_keys, self.anchors, raw_ranges_2d)

        if not self.initialized:
            if pos_lse is not None:
                self.initialize(pos_lse, timestamp=cycle_t)
            return self.state.copy(), pos_lse, corr_ranges_2d

        self.predict(v, deg, now=cycle_t)
        gdop = uwb_common.compute_gdop(self.state, self.anchor_keys, self.anchors)
        pos_cnn = self.update_sequential(corr_ranges_2d, cycle_plos, gdop)

        return pos_cnn, pos_lse, corr_ranges_2d

def load_or_infer_cycles(csv_path, model_path=None):
    df = pd.read_csv(csv_path)
    print(f"[*] Đã nạp {len(df):,} bản ghi từ file: {Path(csv_path).name}")

    has_precomputed = ('bias_hat' in df.columns) and ('p_los' in df.columns)
    ai_engine = None
    if not has_precomputed:
        print("[*] File CSV chưa có trường dự đoán AI. Đang nạp mô hình Tiny 1D-CNN để suy luận trực tiếp...")
        m_file = model_path if model_path else resolve_file("models/fgo_ekf_weights_numpy.npz")
        ai_engine = TinyCNNNumpyEngine(m_file)
        print(f"[+] Đã sẵn sàng Tiny 1D-CNN từ: {m_file}")

    # Nhận diện tên cột
    r_col = 'range_raw_3d' if 'range_raw_3d' in df.columns else 'range'
    v_col = 'robot_v' if 'robot_v' in df.columns else 'robot_V'
    deg_col = 'robot_deg' if 'robot_deg' in df.columns else 'robot_heading'
    t_col = 'timestamp'

    # Kiểm tra CIR
    cir_prefix = 'cir_' if 'cir_0' in df.columns else ('CIR' if 'CIR0' in df.columns else None)
    meta_cols = ['FP_IDX', 'FP_AMP1', 'FP_AMP2', 'FP_AMP3', 'STDEV_NOISE', 'CIR_PWR', 'MAX_NOISE']

    cycles = []
    curr_3d = {}
    curr_2d_raw = {}
    curr_bias = {}
    curr_plos = {}
    last_v = 0.0
    last_deg = 0.0

    for idx, row in df.iterrows():
        aid = str(row['anchor_id']).lower()
        if not aid.startswith('0x'):
            aid = f"0x{aid}"

        r3d = float(row[r_col])
        r2d = float(row.get('range_proj_2d', np.sqrt(max(10.0, r3d**2 - 1200.0**2))))

        if has_precomputed:
            b_hat = float(row['bias_hat'])
            p_los = float(row['p_los'])
        else:
            if cir_prefix and ai_engine:
                cir = np.array([float(row[f"{cir_prefix}{i}"]) for i in range(50)], dtype=np.float32)
                meta_vec = []
                for m in meta_cols:
                    meta_vec.append(float(row[m]) if m in row else 0.0)
                meta = np.array(meta_vec, dtype=np.float32)
                b_hat, p_los, _ = ai_engine.predict(cir, meta)
            else:
                b_hat, p_los = 0.0, 0.5

        last_v = float(row.get(v_col, 0.0))
        last_deg = float(row.get(deg_col, 0.0))

        curr_3d[aid] = r3d
        curr_2d_raw[aid] = r2d
        curr_bias[aid] = b_hat
        curr_plos[aid] = p_los

        if len(curr_3d) == 4:
            cycles.append({
                't': float(row[t_col]),
                'v': last_v,
                'deg': last_deg,
                'ranges_3d': curr_3d.copy(),
                'ranges_2d_raw': curr_2d_raw.copy(),
                'biases': curr_bias.copy(),
                'plos': curr_plos.copy()
            })
            curr_3d.clear()
            curr_2d_raw.clear()
            curr_bias.clear()
            curr_plos.clear()

    print(f"[+] Đã trích xuất thành công {len(cycles):,} chu kỳ 4-Anchor hoàn chỉnh.")
    return cycles, df

def run_classification_ablation(csv_path, out_dir=".", x0=301.0, y0=789.0, len_x=8590.0, len_y=3170.0):
    cycles, df = load_or_infer_cycles(csv_path)
    N_c = len(cycles)
    if N_c == 0:
        print("❌ Không có chu kỳ đo hợp lệ nào!")
        return

    # Tọa độ các đỉnh quy chuẩn
    P1 = np.array([x0, y0])
    P2 = np.array([x0 + len_x, y0])
    P3 = np.array([x0 + len_x, y0 + len_y])
    P4 = np.array([x0, y0 + len_y])

    results = []

    print("\n" + "=" * 80)
    print("  📊 CHẠY ABLATION STUDY: BÓC TÁCH ĐÓNG GÓP CỦA PHÂN LOẠI (CLASSIFICATION)")
    print("=" * 80)

    # 1. Baseline LSE Thô
    print("  [1/5] Đang giải Baseline LSE Thô (Thuần UWB 4-Anchor, Không AI/EKF)...")
    t0 = time.time()
    lse_poses = [uwb_common.solve_lse_full(ANCHOR_KEYS, DEFAULT_ANCHORS, c['ranges_2d_raw']) for c in cycles]
    lat_1 = (time.time() - t0) / N_c * 1000.0
    errs_1 = calc_errors_rect(lse_poses, P1, P2, P3, P4)
    results.append(compute_stats(errs_1, "1. Baseline LSE Thô (No AI, No EKF)", lat_1))

    # 2. SF-EKF Thô
    print("  [2/5] Đang giải Baseline SF-EKF Thô (UWB Thô + Odometry, Không AI)...")
    t0 = time.time()
    sf_tracker = uwb_common.RealtimeBaselineEKFTracker(DEFAULT_ANCHORS, 1200.0) if hasattr(uwb_common, 'RealtimeBaselineEKFTracker') else None
    if not sf_tracker:
        import realtime_ekf
        sf_tracker = realtime_ekf.RealtimeBaselineEKFTracker(DEFAULT_ANCHORS, 1200.0)
    sf_poses = [sf_tracker.process_cycle(c['t'], c['v'], c['deg'], c['ranges_3d'])[0] for c in cycles]
    lat_2 = (time.time() - t0) / N_c * 1000.0
    errs_2 = calc_errors_rect(sf_poses, P1, P2, P3, P4)
    results.append(compute_stats(errs_2, "2. SF-EKF Thô (Raw UWB + Odom, No AI)", lat_2))

    # 3. CNN-LSE
    print("  [3/5] Đang giải CNN-LSE (Chỉ bù Bias CNN, Không EKF)...")
    t0 = time.time()
    cnn_lse_poses = []
    for c in cycles:
        corr_2d = {aid: max(10.0, c['ranges_2d_raw'][aid] - c['biases'].get(aid, 0.0)) for aid in ANCHOR_KEYS}
        cnn_lse_poses.append(uwb_common.solve_lse_full(ANCHOR_KEYS, DEFAULT_ANCHORS, corr_2d))
    lat_3 = (time.time() - t0) / N_c * 1000.0
    errs_3 = calc_errors_rect(cnn_lse_poses, P1, P2, P3, P4)
    results.append(compute_stats(errs_3, "3. CNN-LSE (Bias Correction Only, No EKF)", lat_3))

    # 4. CNN-EKF Không có Classify (Regression Only)
    print("  [4/5] Đang giải CNN-EKF [KHÔNG CÓ CLASSIFY] (Chỉ bù Bias, gamma_LOS = 1.0)...")
    t0 = time.time()
    tracker_no_cls = CNNEKFAblationTracker(DEFAULT_ANCHORS, 1200.0, use_classification=False)
    poses_no_cls = [tracker_no_cls.process_cycle(c['t'], c['v'], c['deg'], c['ranges_3d'], c['biases'], c['plos'])[0] for c in cycles]
    lat_4 = (time.time() - t0) / N_c * 1000.0
    errs_no_cls = calc_errors_rect(poses_no_cls, P1, P2, P3, P4)
    results.append(compute_stats(errs_no_cls, "4. CNN-EKF w/o Classification (Regression Only)", lat_4))

    # 5. CNN-EKF Có Classify (Proposed Dual-Task)
    print("  [5/5] Đang giải CNN-EKF [CÓ CLASSIFY] (Proposed: Bias + p_LOS Adaptive Covariance)...")
    t0 = time.time()
    tracker_with_cls = CNNEKFAblationTracker(DEFAULT_ANCHORS, 1200.0, use_classification=True, gamma_mode='soft')
    poses_with_cls = [tracker_with_cls.process_cycle(c['t'], c['v'], c['deg'], c['ranges_3d'], c['biases'], c['plos'])[0] for c in cycles]
    lat_5 = (time.time() - t0) / N_c * 1000.0
    errs_with_cls = calc_errors_rect(poses_with_cls, P1, P2, P3, P4)
    results.append(compute_stats(errs_with_cls, "5. CNN-EKF w/ Classification (Proposed Dual-Task)", lat_5))

    df_res = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("      🏆 BẢNG TỔNG HỢP ABLATION STUDY: PHÂN LOẠI (CLASSIFICATION) TRÊN TOÀN BỘ RUN")
    print("=" * 90)
    print(df_res.to_string(index=False))

    # Bóc tách theo đoạn thẳng vs đoạn xoay (nếu có 4 góc xoay)
    # Tự động chia theo 4 góc nếu là hình chữ nhật
    N = len(poses_no_cls)
    # Xác định các phân đoạn dựa trên tỷ lệ chu kỳ
    c_p1_end = int(N * 0.36)
    c_t1_end = int(N * 0.39)
    c_p2_end = int(N * 0.50)
    c_t2_end = int(N * 0.52)
    c_p3_end = int(N * 0.85)
    c_t3_end = int(N * 0.87)
    c_p4_end = int(N * 0.98)
    
    seg_definitions = [
        ("Cạnh 1 (P1 -> P2, +X)", 0, c_p1_end, "straight"),
        ("Xoay 1 (Tại góc P2)", c_p1_end, c_t1_end, "turn"),
        ("Cạnh 2 (P2 -> P3, +Y)", c_t1_end, c_p2_end, "straight"),
        ("Xoay 2 (Tại góc P3)", c_p2_end, c_t2_end, "turn"),
        ("Cạnh 3 (P3 -> P4, -X)", c_t2_end, c_p3_end, "straight"),
        ("Xoay 3 (Tại góc P4)", c_p3_end, c_t3_end, "turn"),
        ("Cạnh 4 (P4 -> P1, -Y)", c_t3_end, c_p4_end, "straight"),
        ("Xoay 4 (Tại góc P1 về đích)", c_p4_end, N, "turn"),
    ]

    seg_rows = []
    for sname, s_start, s_end, stype in seg_definitions:
        sub_no = np.array(poses_no_cls)[s_start:s_end]
        sub_with = np.array(poses_with_cls)[s_start:s_end]
        e_no = calc_errors_rect(sub_no, P1, P2, P3, P4)
        e_with = calc_errors_rect(sub_with, P1, P2, P3, P4)
        seg_rows.append({
            "Phân đoạn": sname,
            "Loại": stype,
            "Số chu kỳ": len(sub_no),
            "RMSE w/o Cls (mm)": float(np.sqrt(np.mean(e_no**2))),
            "Median w/o Cls (mm)": float(np.median(e_no)),
            "RMSE w/ Cls (mm)": float(np.sqrt(np.mean(e_with**2))),
            "Median w/ Cls (mm)": float(np.median(e_with)),
            "Cải thiện RMSE (%)": float((np.sqrt(np.mean(e_no**2)) - np.sqrt(np.mean(e_with**2))) / np.sqrt(np.mean(e_no**2)) * 100.0)
        })

    df_segs = pd.DataFrame(seg_rows)
    print("\n" + "=" * 90)
    print("      🔍 BÓC TÁCH CHI TIẾT: CÓ CLASSIFY VS KHÔNG CÓ CLASSIFY QUA TỪNG PHÂN ĐOẠN")
    print("=" * 90)
    print(df_segs.to_string(index=False))

    # Lưu ra CSV
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_csv = out_path / "ablation_classification_summary.csv"
    segs_csv = out_path / "ablation_classification_segments.csv"

    df_res.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    df_segs.to_csv(segs_csv, index=False, encoding="utf-8-sig")
    print("\n" + "=" * 90)
    print(f"🎉 ĐÃ HOÀN TẤT VÀ LƯU KẾT QUẢ:")
    print(f"📁 Bảng tổng hợp : {summary_csv.resolve()}")
    print(f"📁 Bảng phân đoạn: {segs_csv.resolve()}")
    print("=" * 90)

def main():
    parser = argparse.ArgumentParser(description="Chạy Ablation Study: Bóc tách vai trò của Classification Head trong CNN-EKF.")
    parser.add_argument("-i", "--input", default="/run/media/leonas/DATA/Graduation-Thesis/Data/Moving/HCN_combo6.csv",
                        help="Đường dẫn file CSV dữ liệu")
    parser.add_argument("-o", "--output-dir", default=str(FORPI_DIR / "ablation_results"),
                        help="Thư mục xuất file kết quả CSV")
    parser.add_argument("--x0", type=float, default=301.0, help="Tọa độ X ban đầu (mm)")
    parser.add_argument("--y0", type=float, default=789.0, help="Tọa độ Y ban đầu (mm)")
    parser.add_argument("--len-x", type=float, default=8590.0, help="Chiều dài cạnh X (mm)")
    parser.add_argument("--len-y", type=float, default=3170.0, help="Chiều dài cạnh Y (mm)")
    args = parser.parse_args()

    run_classification_ablation(args.input, args.output_dir, args.x0, args.y0, args.len_x, args.len_y)

if __name__ == "__main__":
    main()
