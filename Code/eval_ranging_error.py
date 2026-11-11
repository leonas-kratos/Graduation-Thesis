#!/usr/bin/env python3
"""
eval_ranging_error.py
=====================
Đọc dữ liệu cự ly từ cổng serial (/dev/ttyACM0) cho N mẫu tĩnh, so sánh với
khoảng cách thực tế (Ground Truth) và đánh giá độ chính xác TRƯỚC và SAU KHI
được hiệu chỉnh bởi mô hình AI Tiny-CNN (Deep Learning Bias Correction).

Hỗ trợ:
  - Dự đoán bias tức thời theo thời gian thực (Realtime).
  - Tự động nạp bộ mô hình AI tối ưu: Pure NumPy Engine (.npz) / TFLite / Keras.
  - Hiển thị thanh tiến trình Realtime so sánh trực quan (Raw vs Corrected).
  - Bảng thống kê đối chiếu Before & After:
      * Cự ly trung bình (Mean Range), Min, Max, Median
      * Sai số hệ thống (Mean Error / Bias)
      * Sai số tuyệt đối trung bình (MAE) & Max Error
      * Độ lệch chuẩn (Std Dev) & Phương sai (Variance)
      * Căn bậc hai sai số toàn phương trung bình (RMSE)
      * Tỷ lệ phần trăm cải thiện sai số (% RMSE Reduction)
  - Xuất dữ liệu chi tiết ra file CSV gồm cả trước và sau hiệu chỉnh.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import serial

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_BAUD = 921600
DEFAULT_MODEL_DIR = "/run/media/leonas/DATA/Graduation-Thesis/models"
N_META_FIELDS = 9  # aid, range, FP_IDX, FP_AMP1..3, STDEV_NOISE, CIR_PWR, MAX_NOISE
N_CIR = 50


# ---------------------------------------------------------------------------
# Quản lý đường dẫn Model & Scaler
# ---------------------------------------------------------------------------
def resolve_model_file(filename: str, search_dirs=None) -> Path:
    target = Path(filename)
    if target.exists():
        return target
    candidates = [
        Path(DEFAULT_MODEL_DIR) / filename,
        Path(__file__).resolve().parent / filename,
        Path(__file__).resolve().parent / "models" / filename,
        Path(__file__).resolve().parent.parent / "models" / filename,
        Path("models") / filename,
    ]
    if search_dirs:
        for d in search_dirs:
            candidates.insert(0, Path(d) / filename)
    for c in candidates:
        if c.exists():
            return c
    return target


# ---------------------------------------------------------------------------
# Pure NumPy Tiny 1D-CNN Inference Engine
# ---------------------------------------------------------------------------
class TinyCNNNumpyEngine:
    """Mô hình Tiny 1D-CNN thuần NumPy 100%, siêu nhẹ và chạy cực nhanh không cần TF/TFLite."""
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.scaler_mean = data["scaler_mean"]
        self.scaler_scale = data["scaler_scale"]

        self.w_conv1 = data["w_conv1"]  # (5, 1, 16)
        self.b_conv1 = data["b_conv1"]  # (16,)
        self.gamma_bn1 = data["gamma_bn1"]
        self.beta_bn1 = data["beta_bn1"]
        self.mean_bn1 = data["mean_bn1"]
        self.var_bn1 = data["var_bn1"]

        self.w_conv2 = data["w_conv2"]  # (3, 16, 32)
        self.b_conv2 = data["b_conv2"]  # (32,)
        self.gamma_bn2 = data["gamma_bn2"]
        self.beta_bn2 = data["beta_bn2"]
        self.mean_bn2 = data["mean_bn2"]
        self.var_bn2 = data["var_bn2"]

        self.w_dense = data["w_dense"]  # (448, 32)
        self.b_dense = data["b_dense"]  # (32,)
        self.w_bias = data["w_bias"]    # (32, 1)
        self.b_bias = data["b_bias"]    # (1,)
        self.has_cls = "w_cls" in data and np.any(data["w_cls"] != 0)
        if self.has_cls:
            self.w_cls = data["w_cls"]  # (32, 3)
            self.b_cls = data["b_cls"]  # (3,)
        else:
            self.w_cls = None
            self.b_cls = None

    @staticmethod
    def _conv1d_same(x, w, b):
        L, _ = x.shape
        K, _, C_out = w.shape
        pad_left = (K - 1) // 2
        pad_right = K - 1 - pad_left
        x_pad = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant")
        out = np.zeros((L, C_out), dtype=np.float32)
        for i in range(L):
            patch = x_pad[i:i+K]
            out[i] = np.sum(patch[:, :, None] * w, axis=(0, 1)) + b
        return out

    @staticmethod
    def _maxpool1d(x, pool_size=2):
        L, C = x.shape
        new_L = L // pool_size
        return x[:new_L * pool_size].reshape(new_L, pool_size, C).max(axis=1)

    @staticmethod
    def _batchnorm(x, gamma, beta, mean, var, eps=1e-3):
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    @staticmethod
    def _softmax(x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def predict(self, feat_57d_raw):
        """Đầu vào: vector 57 số thực thô. Đầu ra: bias_hat (float mm), probs hoặc None."""
        # 1. Chuẩn hóa Z-score
        x = (feat_57d_raw - self.scaler_mean) / self.scaler_scale
        x = x.reshape(57, 1).astype(np.float32)

        # 2. Block 1: Conv1D -> BN -> ReLU -> MaxPool
        x = self._conv1d_same(x, self.w_conv1, self.b_conv1)
        x = self._batchnorm(x, self.gamma_bn1, self.beta_bn1, self.mean_bn1, self.var_bn1)
        x = np.maximum(x, 0)
        x = self._maxpool1d(x, 2)

        # 3. Block 2: Conv1D -> BN -> ReLU -> MaxPool
        x = self._conv1d_same(x, self.w_conv2, self.b_conv2)
        x = self._batchnorm(x, self.gamma_bn2, self.beta_bn2, self.mean_bn2, self.var_bn2)
        x = np.maximum(x, 0)
        x = self._maxpool1d(x, 2)

        # 4. Dense Shared Layer
        flat = x.flatten()
        feat = np.maximum(flat @ self.w_dense + self.b_dense, 0)

        # 5. Output: Bias regression
        bias_hat = float((feat @ self.w_bias + self.b_bias)[0])
        if self.has_cls and self.w_cls is not None:
            probs = self._softmax(feat @ self.w_cls + self.b_cls)
            return bias_hat, probs
        return bias_hat, None


def load_ai_engine(model_dir: str = DEFAULT_MODEL_DIR):
    """Nạp engine AI phù hợp nhất."""
    search_dirs = [model_dir] if model_dir else []
    npz_path = resolve_model_file("fgo_ekf_weights_numpy.npz", search_dirs)
    tflite_path = resolve_model_file("fgo_ekf_tiny_cnn.tflite", search_dirs)
    keras_path = resolve_model_file("fgo_ekf_tiny_cnn.keras", search_dirs)
    scaler_path = resolve_model_file("scaler_57d.pkl", search_dirs)

    # 1. Thử NumPy Engine (.npz)
    if npz_path.exists():
        print(f"[+] Đã tải Tiny-CNN Pure NumPy Engine: {npz_path.name}")
        return TinyCNNNumpyEngine(npz_path), "NumPy (.npz)"

    # 2. Thử TFLite Engine
    if tflite_path.exists() and scaler_path.exists():
        try:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                import tensorflow.lite as tflite
                Interpreter = tflite.Interpreter
            import joblib

            scaler = joblib.load(scaler_path)
            interp = Interpreter(model_path=str(tflite_path))
            interp.allocate_tensors()
            in_details = interp.get_input_details()
            out_details = interp.get_output_details()

            class TFLiteWrapper:
                def predict(self, raw_feat):
                    feat_scaled = scaler.transform(raw_feat.reshape(1, 57)).astype(np.float32)
                    interp.set_tensor(in_details[0]["index"], feat_scaled)
                    interp.invoke()
                    b = interp.get_tensor(out_details[0]["index"])
                    p = interp.get_tensor(out_details[1]["index"]) if len(out_details) > 1 else None
                    return float(b[0, 0]), (p[0] if p is not None else None)

            print(f"[+] Đã tải Tiny-CNN TFLite Engine: {tflite_path.name}")
            return TFLiteWrapper(), "TFLite (.tflite)"
        except Exception as e:
            print(f"[!] Lỗi khi nạp TFLite Engine: {e}")

    # 3. Thử Keras Engine
    if keras_path.exists() and scaler_path.exists():
        try:
            import tensorflow as tf
            import joblib
            scaler = joblib.load(scaler_path)
            model = tf.keras.models.load_model(keras_path)

            class KerasWrapper:
                def predict(self, raw_feat):
                    feat_scaled = scaler.transform(raw_feat.reshape(1, 57)).astype(np.float32)
                    out = model(feat_scaled, training=False)
                    if isinstance(out, (list, tuple)):
                        bias_hat = float(out[0].numpy()[0, 0])
                        probs = out[1].numpy()[0]
                    else:
                        bias_hat = float(out.numpy()[0, 0])
                        probs = None
                    return bias_hat, probs

            print(f"[+] Đã tải Tiny-CNN Keras Engine: {keras_path.name}")
            return KerasWrapper(), "Keras (.keras)"
        except Exception as e:
            print(f"[!] Lỗi khi nạp Keras Engine: {e}")

    print("[!] CẢNH BÁO: Không tìm thấy model hiệu chỉnh nào trong thư mục models!")
    return None, "None"


# ---------------------------------------------------------------------------
# Tiện ích chuyển đổi và nhập liệu
# ---------------------------------------------------------------------------
def parse_ground_truth(val_str: str) -> float:
    """Chuyển chuỗi nhập ground truth thành giá trị mm."""
    s = val_str.strip().lower()
    if s.endswith("mm"):
        return float(s[:-2].strip())
    elif s.endswith("cm"):
        return float(s[:-2].strip()) * 10.0
    elif s.endswith("m"):
        return float(s[:-1].strip()) * 1000.0
    
    val = float(s)
    if 0 < val < 20.0 and "." in s:
        print(f"  [i] Tự động nhận diện {val} là mét -> {val * 1000:.1f} mm")
        return val * 1000.0
    return val


def get_interactive_inputs():
    """Hỏi tương tác nếu người dùng không truyền tham số CLI."""
    print("=" * 68)
    print("   ĐÁNH GIÁ ĐỘ CHÍNH XÁC CỰ LY REALTIME: TRƯỚC VÀ SAU HIỆU CHỈNH")
    print("=" * 68)

    # 1. Số lượng mẫu N
    while True:
        try:
            samples_str = input(">> Nhập số lượng mẫu N cần thu thập (VD: 100, 500, 1000): ").strip()
            total_samples = int(samples_str)
            if total_samples > 0:
                break
            print("[!] Số lượng mẫu N phải lớn hơn 0.")
        except ValueError:
            print("[!] Vui lòng nhập số nguyên hợp lệ.")

    # 2. Ground Truth
    while True:
        try:
            gt_str = input(">> Nhập khoảng cách thực tế Ground Truth (VD: 2500 mm hoặc 2.5 m): ").strip()
            if not gt_str:
                print("[!] Ground Truth không được để trống.")
                continue
            gt_mm = parse_ground_truth(gt_str)
            if gt_mm <= 0:
                print("[!] Khoảng cách Ground Truth phải lớn hơn 0.")
                continue
            break
        except ValueError:
            print("[!] Khoảng cách không hợp lệ. Vui lòng nhập số (VD: 2500 hoặc 2.5m).")

    # 3. Nhãn trạng thái đo
    label = input(">> Nhập nhãn kịch bản đo (Enter để mặc định 'STATIC_EVAL'): ").strip()
    if not label:
        label = "STATIC_EVAL"

    # 4. File lưu CSV
    save_choice = input(">> Bạn có muốn lưu dữ liệu đo chi tiết ra file CSV không? (y/N): ").strip().lower()
    out_file = None
    if save_choice in ("y", "yes"):
        default_name = f"ranging_eval_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        custom_name = input(f"   Nhập tên file (Enter để mặc định: result/{default_name}): ").strip()
        out_file = custom_name if custom_name else f"result/{default_name}"

    return total_samples, gt_mm, label, out_file


# ---------------------------------------------------------------------------
# Xử lý gói Serial & Đặc trưng
# ---------------------------------------------------------------------------
def parse_serial_packet(line: str):
    """Trích xuất (anchor_id, range_raw, feat_57d).

    Hỗ trợ 2 định dạng:
      1. Gói đầy đủ (chứa Range, Diagnostics, 50 CIR) -> trích xuất 57 đặc trưng chuẩn để AI dự đoán bias.
      2. Gói rút gọn (chỉ có anchor_id, range) -> feat_57d = None.
    """
    clean = line.rstrip("|").strip()
    parts = [p.strip() for p in clean.split(",") if p.strip()]
    if not parts:
        return None, None, None

    # Xác định anchor_id và range_val
    aid = None
    r_val = None

    if parts[0].lower().startswith("0x"):
        if len(parts) >= 2:
            try:
                aid = parts[0].lower()
                r_val = float(parts[1])
            except ValueError:
                return None, None, None
    else:
        try:
            aid = "unknown"
            r_val = float(parts[0])
        except ValueError:
            return None, None, None

    if r_val is None or r_val <= 0:
        return None, None, None

    # Kiểm tra xem có đủ trường để tạo vector 57 đặc trưng không
    # Gói chuẩn: anchor_id, range, FP_IDX, FP_AMP1..3, STDEV_NOISE, CIR_PWR, MAX_NOISE (9 trường) + 50 CIR
    if len(parts) >= N_META_FIELDS + N_CIR:
        try:
            # parts[1] là range_raw
            fp_idx = float(parts[2])
            fp_amp1 = float(parts[3])
            fp_amp2 = float(parts[4])
            fp_amp3 = float(parts[5])
            stdev_noise = float(parts[6])
            cir_pwr = float(parts[7])
            max_noise = float(parts[8])

            cir_samples = []
            for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                try:
                    cir_samples.append(float(int(x, 16)))
                except ValueError:
                    cir_samples.append(float(x))

            # Thứ tự feature_cols: CIR0..49, CIR_PWR, FP_AMP1, FP_AMP2, FP_AMP3, STDEV_NOISE, MAX_NOISE, range
            phy_vec = [cir_pwr, fp_amp1, fp_amp2, fp_amp3, stdev_noise, max_noise, r_val]
            feat_57d = np.array(cir_samples + phy_vec, dtype=np.float32)
            return aid, r_val, feat_57d
        except Exception:
            pass

    return aid, r_val, None


# ---------------------------------------------------------------------------
# Tính toán thống kê
# ---------------------------------------------------------------------------
def compute_stats(ranges_list, errors_list):
    n = len(ranges_list)
    if n == 0:
        return {}
    r = np.array(ranges_list, dtype=np.float64)
    e = np.array(errors_list, dtype=np.float64)
    return {
        "mean_r": float(np.mean(r)),
        "min_r": float(np.min(r)),
        "max_r": float(np.max(r)),
        "median_r": float(np.median(r)),
        "bias": float(np.mean(e)),
        "mae": float(np.mean(np.abs(e))),
        "max_err": float(np.max(np.abs(e))),
        "var": float(np.var(r, ddof=1)) if n > 1 else 0.0,
        "std": float(np.std(r, ddof=1)) if n > 1 else 0.0,
        "rmse": float(np.sqrt(np.mean(e ** 2))),
    }


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Đo cự ly tĩnh N mẫu qua Serial, đánh giá và so sánh sai số TRƯỚC & SAU khi nạp AI model."
    )
    parser.add_argument("-n", "--samples", type=int, default=None, help="Số lượng mẫu N cần đọc")
    parser.add_argument("-g", "--gt", "--ground-truth", dest="gt", type=str, default=None,
                        help="Khoảng cách thực tế Ground Truth (VD: 2500 hoặc 2.5m)")
    parser.add_argument("-l", "--label", type=str, default=None, help="Nhãn kịch bản đo (VD: STATIC_LOS, NLOS_BOARD)")
    parser.add_argument("-p", "--port", type=str, default=DEFAULT_PORT, help=f"Cổng serial (mặc định: {DEFAULT_PORT})")
    parser.add_argument("-b", "--baud", type=int, default=DEFAULT_BAUD, help=f"Baudrate (mặc định: {DEFAULT_BAUD})")
    parser.add_argument("-m", "--model-dir", type=str, default=DEFAULT_MODEL_DIR,
                        help=f"Thư mục chứa model (mặc định: {DEFAULT_MODEL_DIR})")
    parser.add_argument("-o", "--output", type=str, default=None, help="Đường dẫn file CSV lưu chi tiết mẫu đo")
    args = parser.parse_args()

    # Nhận tham số từ CLI hoặc hỏi tương tác
    if args.samples is None or args.gt is None:
        total_samples, gt_mm, label, out_csv = get_interactive_inputs()
    else:
        total_samples = args.samples
        gt_mm = parse_ground_truth(args.gt)
        label = args.label if args.label else "STATIC_EVAL"
        out_csv = args.output

    gt_m = gt_mm / 1000.0

    # Nạp mô hình AI
    print("\n" + "─" * 68)
    ai_engine, engine_name = load_ai_engine(args.model_dir)
    print(f"[*] Engine AI hiệu chỉnh  : {engine_name}")
    print(f"[*] Cổng kết nối          : {args.port} @ {args.baud} baud")
    print(f"[*] Số mẫu cần đọc (N)    : {total_samples:,} mẫu")
    print(f"[*] Ground Truth (GT)     : {gt_mm:,.1f} mm  ({gt_m:.4f} m)")
    print(f"[*] Kịch bản / Nhãn       : {label}")
    if out_csv:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[*] File CSV đầu ra       : {out_path.resolve()}")
    else:
        out_path = None
    print("─" * 68 + "\n")

    # Mở cổng serial
    try:
        ser = serial.Serial(port=args.port, baudrate=args.baud, timeout=1.0)
        time.sleep(0.2)
        ser.reset_input_buffer()
        _ = ser.readline()
        print(f"[+] Đã mở thành công cổng {args.port}!")
    except Exception as e:
        print(f"[-] LỖI: Không thể mở cổng serial {args.port}: {e}")
        print("    Gợi ý: Kiểm tra cáp USB hoặc quyền truy cập (vd: sudo chmod 666 /dev/ttyACM0).")
        sys.exit(1)

    csv_writer = None
    csv_file = None
    if out_path:
        csv_file = open(out_path, mode="w", newline="", encoding="utf-8-sig")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "sample_idx", "timestamp", "anchor_id",
            "range_raw_mm", "bias_hat_mm", "range_corr_mm",
            "gt_mm", "err_raw_mm", "err_corr_mm", "label"
        ])

    raw_ranges = []
    raw_errors = []
    corr_ranges = []
    corr_errors = []
    bias_preds = []
    anchor_set = set()

    start_time = time.time()
    last_ui_time = start_time
    recent_cnt = 0
    speed_sps = 0.0

    print("[*] Đang bắt đầu đo và hiệu chỉnh Realtime... (Nhấn Ctrl+C để dừng sớm)\n")

    try:
        while len(raw_ranges) < total_samples:
            raw_line = ser.readline().decode("utf-8", errors="ignore")
            if not raw_line:
                continue

            aid, r_raw, feat_57d = parse_serial_packet(raw_line)
            if r_raw is None:
                continue

            # Dự đoán bias qua AI model
            bias_hat = 0.0
            if ai_engine is not None and feat_57d is not None:
                try:
                    bias_pred, _ = ai_engine.predict(feat_57d)
                    bias_hat = float(bias_pred)
                except Exception:
                    bias_hat = 0.0

            # Tính cự ly sau hiệu chỉnh
            r_corr = max(10.0, r_raw - bias_hat)

            # Tính sai số
            e_raw = r_raw - gt_mm
            e_corr = r_corr - gt_mm

            idx = len(raw_ranges) + 1
            raw_ranges.append(r_raw)
            raw_errors.append(e_raw)
            corr_ranges.append(r_corr)
            corr_errors.append(e_corr)
            bias_preds.append(bias_hat)
            anchor_set.add(aid)
            recent_cnt += 1

            if csv_writer:
                csv_writer.writerow([
                    idx,
                    datetime.now().isoformat(timespec="milliseconds"),
                    aid,
                    round(r_raw, 2),
                    round(bias_hat, 2),
                    round(r_corr, 2),
                    round(gt_mm, 2),
                    round(e_raw, 2),
                    round(e_corr, 2),
                    label
                ])

            # Cập nhật hiển thị giao diện console Realtime
            now = time.time()
            if now - last_ui_time >= 0.08 or len(raw_ranges) == total_samples:
                dt = now - last_ui_time
                if dt > 0:
                    speed_sps = recent_cnt / dt
                recent_cnt = 0
                last_ui_time = now

                cur_cnt = len(raw_ranges)
                bar_len = 16
                filled = int(bar_len * cur_cnt / total_samples)
                bar = "█" * filled + "░" * (bar_len - filled)

                s_raw = "+" if e_raw >= 0 else ""
                s_corr = "+" if e_corr >= 0 else ""

                sys.stdout.write(
                    f"\r[{bar}] {cur_cnt}/{total_samples} "
                    f"| RAW: {r_raw:6.1f} ({s_raw}{e_raw:5.1f}) "
                    f"| CORR: {r_corr:6.1f} ({s_corr}{e_corr:5.1f}) "
                    f"| Bias: {bias_hat:+5.1f} mm "
                    f"| {speed_sps:4.1f} sps"
                )
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n[!] Đã nhận tín hiệu dừng sớm (Ctrl+C). Đang tổng hợp kết quả...")
    finally:
        if csv_file:
            csv_file.flush()
            csv_file.close()
        ser.close()

    total_time = time.time() - start_time
    n = len(raw_ranges)

    if n == 0:
        print("\n[!] Không thu thập được mẫu dữ liệu hợp lệ nào.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # TÍNH TOÁN VÀ ĐỐI CHIẾU THỐNG KÊ (BEFORE vs AFTER)
    # ══════════════════════════════════════════════════════════════════════════
    s_raw = compute_stats(raw_ranges, raw_errors)
    s_corr = compute_stats(corr_ranges, corr_errors)
    mean_bias_hat = float(np.mean(bias_preds))

    # Mức cải thiện RMSE và MAE
    rmse_diff = s_raw["rmse"] - s_corr["rmse"]
    rmse_imprv_pct = (rmse_diff / s_raw["rmse"] * 100.0) if s_raw["rmse"] > 0 else 0.0
    mae_diff = s_raw["mae"] - s_corr["mae"]
    mae_imprv_pct = (mae_diff / s_raw["mae"] * 100.0) if s_raw["mae"] > 0 else 0.0

    print("\n\n" + "=" * 76)
    print("      KẾT QUẢ ĐỐI CHIẾU ĐỘ CHÍNH XÁC: TRƯỚC vs SAU KHI HIỆU CHỈNH AI")
    print("=" * 76)
    print(f" Kịch bản / Nhãn        : {label}")
    print(f" Cổng kết nối            : {args.port} @ {args.baud} baud")
    print(f" Model Engine            : {engine_name}")
    print(f" Anchor ID phát hiện     : {', '.join(sorted(anchor_set)) if anchor_set else 'None'}")
    print(f" Số mẫu thu thập         : {n:,} / {total_samples:,} mẫu ({n/total_samples*100:.1f}%)")
    print(f" Thời gian thực hiện    : {total_time:.2f} s ({n/total_time:.1f} sps)")
    print(f" Ground Truth (GT)       : {gt_mm:>10,.2f} mm | {gt_m:>8.4f} m")
    print(f" Bias AI bù trung bình   : {mean_bias_hat:>+10.2f} mm")
    min_max_raw = f"{s_raw['min_r']:.0f}/{s_raw['max_r']:.0f}"
    min_max_corr = f"{s_corr['min_r']:.0f}/{s_corr['max_r']:.0f}"

    print("-" * 76)
    print(f" {'Chỉ số thống kê':<26} | {'TRƯỚC (Raw)':>14} | {'SAU (Corrected)':>15} | {'Cải thiện':>10}")
    print("-" * 76)
    print(f" {'Cự ly đo trung bình':<26} | {s_raw['mean_r']:>11.2f} mm | {s_corr['mean_r']:>12.2f} mm | {s_raw['mean_r'] - s_corr['mean_r']:>+8.2f} mm")
    print(f" {'Cự ly Min / Max':<26} | {min_max_raw:>14} | {min_max_corr:>15} | {'-':>10}")
    print(f" {'Cự ly Median':<26} | {s_raw['median_r']:>11.2f} mm | {s_corr['median_r']:>12.2f} mm | {'-':>10}")
    print(f" {'Sai số TB (Bias)':<26} | {s_raw['bias']:>+11.2f} mm | {s_corr['bias']:>+12.2f} mm | {abs(s_raw['bias']) - abs(s_corr['bias']):>+8.2f} mm")
    print(f" {'Sai số tuyệt đối TB (MAE)':<26} | {s_raw['mae']:>11.2f} mm | {s_corr['mae']:>12.2f} mm | {mae_imprv_pct:>+9.1f}%")
    print(f" {'Sai số lớn nhất (Max Err)':<26} | {s_raw['max_err']:>11.2f} mm | {s_corr['max_err']:>12.2f} mm | {s_raw['max_err'] - s_corr['max_err']:>+8.2f} mm")
    print(f" {'Độ lệch chuẩn (Std Dev σ)':<26} | {s_raw['std']:>11.2f} mm | {s_corr['std']:>12.2f} mm | {s_raw['std'] - s_corr['std']:>+8.2f} mm")
    print(f" {'Phương sai (Variance s²)':<26} | {s_raw['var']:>11.1f} mm²| {s_corr['var']:>12.1f} mm²| {'-':>10}")
    print(f" {'RMSE':<26} | {s_raw['rmse']:>11.2f} mm | {s_corr['rmse']:>12.2f} mm | {rmse_imprv_pct:>+9.1f}%")
    print("-" * 76)
    print(f" Tỷ lệ RMSE / Ground Truth: {s_raw['rmse']/gt_mm*100:>11.2f}%   | {s_corr['rmse']/gt_mm*100:>12.2f}%   | {rmse_imprv_pct:>+9.1f}%")
    print("=" * 76)

    # Đánh giá tổng quan
    if rmse_imprv_pct > 0:
        print(f"\n[+] KẾT QUẢ TÍCH CỰC: Model AI giúp giảm {rmse_imprv_pct:.1f}% sai số RMSE (từ {s_raw['rmse']:.2f} mm xuống {s_corr['rmse']:.2f} mm)!")
    elif rmse_imprv_pct < 0:
        print(f"\n[!] CẢNH BÁO: Model AI làm tăng sai số RMSE {abs(rmse_imprv_pct):.1f}% (kiểm tra điều kiện môi trường hoặc kịch bản LOS/NLOS).")
    else:
        print("\n[*] Sai số trước và sau hiệu chỉnh tương đương nhau.")

    if out_path:
        print(f"\n[+] Đã lưu dữ liệu chi tiết {n:,} mẫu vào file:")
        print(f"    {out_path.resolve()}")
    print()


if __name__ == "__main__":
    main()
