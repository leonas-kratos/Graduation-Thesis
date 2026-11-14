"""
compare_models.py
=================
So sánh hiệu năng giữa 6 mô hình phân loại NLOS/LOS:
  Học máy truyền thống (dùng đặc trưng 2D phẳng):
    1. SVM   — Support Vector Machine (kernel RBF)
    2. RF    — Random Forest (100 cây)
    3. XGB   — XGBoost
  Học sâu (dùng đặc trưng 3D cho sequence models):
    4. LSTM  — Tiny LSTM (32→16 units)
    5. GRU   — Tiny GRU  (32→16 units)
    6. CNN   — Tiny 1D-CNN khớp kiến trúc deploy thực tế (fgo_ekf_tiny_cnn.keras):
                 Input(57) → Reshape(57,1)
                 Conv1D(16,k=5) → BN → ReLU → MaxPool(2)
                 Conv1D(32,k=3) → BN → ReLU → MaxPool(2)
                 Flatten → Dense(32) → ReLU → Dropout → Dense(num_classes, softmax)

Tất cả mô hình được huấn luyện và đánh giá trên cùng tập dữ liệu:
  - Bộ dữ liệu ĐỘNG trong Data/: LOS_315G2, BOARD_315G2, GLASS_315G2, NLOS_315G2, TABLE_315G2
    (các file đo tĩnh *Static* không dùng để huấn luyện)
  - Đặc trưng: cửa sổ CIR quanh First Path 50 mẫu (FP-2..FP+47), ghép thêm
    các đặc trưng kênh trong PHY_COLS khi USE_PHY=True
  - Chia tập theo SPLIT_MODE (mặc định "random"):
      "block"  = mỗi file cắt thành các khối LIÊN TỤC theo thời gian
      "random" = shuffle toàn bộ rồi chia stratified
  - TEST_SOURCE="dynamic": 20% cuối mỗi phiên động làm test
  - Chuẩn hoá StandardScaler fit trên tập Train (SVM/RF/XGB dùng X_tr 2D,
    LSTM/GRU/CNN dùng X_tr_3d (N,57,1))

Tuỳ chọn --labels: chỉ học một TẬP CON các nhãn (ví dụ --labels 0,1,4).
"""

import argparse
import os
import re
import sys
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_recall_fscore_support, classification_report
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[!] xgboost chưa được cài — bỏ qua mô hình XGB. Cài bằng: pip install xgboost")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 456
tf.keras.utils.set_random_seed(SEED)

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "../Data"
RESULT_DIR = BASE_DIR / "../result"

# ── Cấu hình chia tập ─────────────────────────────────────────────────────────
SPLIT_MODE   = "random"   # "block" = chia khối liên tục | "random" = shuffle rồi chia stratified
SPLIT_RATIOS = (0.6, 0.2, 0.2)   # Train / Val / Test

# ── Tập test ──────────────────────────────────────────────────────────────────
TEST_SOURCE  = "dynamic"
SPLIT_RATIOS_STATIC_TEST = (0.9, 0.1)

# ── Đặc trưng & nạp dữ liệu: do split_io.py sở hữu ────────────────────────────
from split_io import (
    SPLIT_DIR,
    LABEL_NAMES, STATIC_PATTERN,
    N_CIR, FP_OFFSET_PRE, FP_OFFSET_POST, MAX_CIR_IDX,
    PHY_COLS, N_PHY, USE_PHY, N_IN, PHY_TAG,
    NUM_CLASSES, CLASS_NAMES, DATA_FILES, SKIPPED_STATIC,
    N_SESSIONS, SESS_TAG, rel_data_path,
    LabelSubset, parse_labels, subset_payload, remap_class_weight,
    split_path, load_split,
)

def mode_name(sub):
    """Tên thư mục kết quả cho tập nhãn ``sub`` (một ``LabelSubset``)."""
    if TEST_SOURCE == "static":
        return f"statictest{PHY_TAG}{sub.tag}"
    return f"{SPLIT_MODE}{SESS_TAG}{PHY_TAG}{sub.tag}"

# Màu cho biểu đồ độ chính xác từng nhãn (theo thứ tự nhãn 0, 1, 2, 3, 4)
CLASS_COLORS = ["#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#8c564b"]

BATCH_SIZE   = 256
EPOCHS       = 150
LR           = 1e-3
ES_PAT       = 15
DROPOUT      = 0.2
L2_REG       = 0

CLASS_WEIGHT = None

# ══════════════════════════════════════════════════════════════════════════════
# Mô hình học máy truyền thống (sklearn — dùng X_tr 2D phẳng)
# ══════════════════════════════════════════════════════════════════════════════

def build_svm(num_classes=None):
    """SVM kernel RBF với xác suất (dùng Platt scaling)."""
    return SVC(kernel="rbf", C=10.0, gamma="scale",
               probability=True, random_state=SEED, cache_size=512)

def build_rf(num_classes=None):
    """Random Forest 100 cây."""
    return RandomForestClassifier(n_estimators=100, max_depth=None,
                                  random_state=SEED, n_jobs=-1)

def build_xgb(num_classes=None):
    """XGBoost."""
    if not HAS_XGB:
        raise RuntimeError("xgboost chưa được cài. Chạy: pip install xgboost")
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         use_label_encoder=False, eval_metric="mlogloss",
                         random_state=SEED, n_jobs=-1)

# ══════════════════════════════════════════════════════════════════════════════
# Mô hình học sâu (Keras — dùng X_tr_3d shape (N,57,1))
# ══════════════════════════════════════════════════════════════════════════════

def build_lstm(input_dim=N_IN, num_classes=None):
    """Tiny LSTM (32→16 units)."""
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    inp = tf.keras.Input(shape=(input_dim, 1), name="lstm_input")
    x = tf.keras.layers.LSTM(32, return_sequences=True, name="lstm_1")(inp)
    x = tf.keras.layers.Dropout(DROPOUT, name="lstm_drop_1")(x)
    x = tf.keras.layers.LSTM(16, return_sequences=False, name="lstm_2")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="lstm_drop_2")(x)
    x = tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=reg, name="dense_shared")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax",
                                kernel_regularizer=reg, name="lstm_output")(x)
    return tf.keras.Model(inp, out, name="LSTM")

def build_gru(input_dim=N_IN, num_classes=None):
    """Tiny GRU (32→16 units)."""
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    inp = tf.keras.Input(shape=(input_dim, 1), name="gru_input")
    x = tf.keras.layers.GRU(32, return_sequences=True, name="gru_1")(inp)
    x = tf.keras.layers.Dropout(DROPOUT, name="gru_drop_1")(x)
    x = tf.keras.layers.GRU(16, return_sequences=False, name="gru_2")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="gru_drop_2")(x)
    x = tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=reg, name="dense_shared")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax",
                                kernel_regularizer=reg, name="gru_output")(x)
    return tf.keras.Model(inp, out, name="GRU")

def build_cnn(input_dim=N_IN, num_classes=None):
    """Tiny 1D-CNN khớp kiến trúc deploy thực tế (fgo_ekf_tiny_cnn.keras).

    Input(57) → Reshape(57,1)
    Conv1D(16,k=5) → BN → ReLU → MaxPool(2)
    Conv1D(32,k=3) → BN → ReLU → MaxPool(2)
    Flatten(448) → Dense(32) → ReLU → Dropout → Dense(num_classes, softmax)
    """
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None

    inp = tf.keras.Input(shape=(input_dim,), name="cir_phy_input")
    x = tf.keras.layers.Reshape((input_dim, 1), name="reshape")(inp)

    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same",
                                kernel_regularizer=reg, name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same",
                                kernel_regularizer=reg, name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(32, kernel_regularizer=reg, name="dense_shared")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="drop")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax",
                                kernel_regularizer=reg, name="output")(x)
    return tf.keras.Model(inp, out, name="CNN")


# ══════════════════════════════════════════════════════════════════════════════
# Đo độ trễ suy luận (ms / sample)
# ══════════════════════════════════════════════════════════════════════════════
def measure_latency_keras(model, sample_input, n_iters=300):
    for _ in range(30):
        _ = model(sample_input, training=False)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model(sample_input, training=False)
    return (time.perf_counter() - t0) / n_iters * 1000

def measure_latency_sklearn(model, sample_input, n_iters=300):
    for _ in range(30):
        model.predict(sample_input)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.predict(sample_input)
    return (time.perf_counter() - t0) / n_iters * 1000

# ══════════════════════════════════════════════════════════════════════════════
# Tiện ích biểu đồ
# ══════════════════════════════════════════════════════════════════════════════
def bar_ylim(series_list, pad=3.0):
    lo = min(float(np.min(np.asarray(s, dtype=float))) for s in series_list)
    return max(0.0, np.floor(lo) - pad - 2), 100.0 + pad


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="So sánh 6 mô hình (SVM, RF, XGB, LSTM, GRU, CNN) trên CIR 57 chiều.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Ví dụ:
  python3 Code/compare_models.py                 # học đủ nhãn của bộ dữ liệu
  python3 Code/compare_models.py --labels 0,1,4  # chỉ LOS, Board, Table
  python3 Code/compare_models.py --dry-run       # xem trước kích thước & tham số
""")
    ap.add_argument("-l", "--labels", default=None, metavar="DS",
                    help="Danh sách nhãn muốn dự đoán, cách nhau bằng dấu phẩy "
                         "(ví dụ 0,3,4). Bỏ trống = học đủ bộ nhãn.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nạp dữ liệu, lọc theo --labels và dựng cả 5 mô hình để kiểm "
                         "tra kích thước đầu ra, rồi thoát — không huấn luyện, không ghi kết quả")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sub  = LabelSubset(parse_labels(args.labels))
    class_weight = remap_class_weight(CLASS_WEIGHT, sub)

    MODE    = mode_name(sub)
    OUT_DIR = RESULT_DIR / f"model_comparison_{MODE}"
    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    file_names = " + ".join(rel_data_path(p) for p, _, _ in DATA_FILES)
    feat_desc  = (f"{N_CIR} mẫu CIR + {N_PHY} đặc trưng vật lý = {N_IN} chiều"
                  if USE_PHY else f"{N_CIR} mẫu CIR (50 chiều)")
    src = (f"{NUM_CLASSES} LỚP / {N_SESSIONS} PHIÊN ĐO" if N_SESSIONS != NUM_CLASSES
           else f"{NUM_CLASSES} FILE")
    print("=" * 80)
    print(f"SO SÁNH 6 MÔ HÌNH: SVM, RF, XGB, LSTM, GRU, CNN TRÊN CIR")
    print(f"Đặc trưng: {feat_desc}")
    print(f"{src}: {file_names}")
    if USE_PHY:
        print(f"{N_PHY} đặc trưng kênh: {', '.join(PHY_COLS)}")
    print(f"NHÃN HỌC: {sub.n}/{NUM_CLASSES} lớp — {sub.as_text()}")
    print(f"TRỌNG SỐ LỚP: {class_weight if class_weight else 'không dùng (đều = 1,0)'}")
    print(f"THƯ MỤC KẾT QUẢ: {OUT_DIR}")
    print("=" * 80)

    # 1. Đọc phép chia ĐÃ ĐÓNG BĂNG từ Data/splits/*.npz
    if SKIPPED_STATIC and TEST_SOURCE != "static":
        print(f"(Bỏ qua {len(SKIPPED_STATIC)} file đo tĩnh: {', '.join(SKIPPED_STATIC)})")
    spath = split_path(SPLIT_MODE, TEST_SOURCE)
    payload = load_split(spath, SPLIT_MODE, TEST_SOURCE)
    if not sub.is_full:
        payload = subset_payload(payload, sub)
    X_tr_raw, y_tr = payload["X_tr"], payload["y_tr"]
    X_va_raw, y_va = payload["X_va"], payload["y_va"]
    X_te_raw, y_te = payload["X_te"], payload["y_te"]
    assert X_tr_raw.shape[1] == N_IN, \
        f"Kỳ vọng {N_IN} đặc trưng, npz đang có {X_tr_raw.shape[1]}"

    _x = [X_tr_raw, X_va_raw] + ([X_te_raw] if TEST_SOURCE == "dynamic" else [])
    _y = [y_tr, y_va] + ([y_te] if TEST_SOURCE == "dynamic" else [])
    X_all, y_all = np.concatenate(_x, axis=0), np.concatenate(_y, axis=0)
    print(f"Tổng số mẫu động: {len(X_all):,} | {X_all.shape[1]} đặc trưng")
    for c, cname in enumerate(sub.names):
        print(f"  Nhãn {cname}: {(y_all == c).sum():,} mẫu")

    # 2. Chuẩn hoá
    print("\n[CHUẨN HOÁ] StandardScaler chỉ fit trên tập Train")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_va = scaler.transform(X_va_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    # Định dạng 3D (N, N_IN, 1) cho LSTM, GRU
    X_tr_3d = np.expand_dims(X_tr, axis=-1)
    X_va_3d = np.expand_dims(X_va, axis=-1)
    X_te_3d = np.expand_dims(X_te, axis=-1)

    # ── Danh sách 6 mô hình ───────────────────────────────────────────────────
    # kind: "sklearn" hoặc "keras"
    # CNN nhận input 2D (N,57) vì có Reshape layer bên trong
    sklearn_configs = []
    if not HAS_XGB:
        sk_names = ["SVM", "RF"]
    else:
        sk_names = ["SVM", "RF", "XGB"]

    models_config = [
        {"name": "SVM",  "kind": "sklearn", "builder": build_svm},
        {"name": "RF",   "kind": "sklearn", "builder": build_rf},
        {"name": "XGB",  "kind": "sklearn", "builder": build_xgb,  "skip": not HAS_XGB},
        {"name": "LSTM", "kind": "keras",   "builder": lambda: build_lstm(num_classes=sub.n),
         "X_tr": X_tr_3d, "X_va": X_va_3d, "X_te": X_te_3d, "sample_input": X_te_3d[:1]},
        {"name": "GRU",  "kind": "keras",   "builder": lambda: build_gru(num_classes=sub.n),
         "X_tr": X_tr_3d, "X_va": X_va_3d, "X_te": X_te_3d, "sample_input": X_te_3d[:1]},
        {"name": "CNN",  "kind": "keras",   "builder": lambda: build_cnn(num_classes=sub.n),
         "X_tr": X_tr,    "X_va": X_va,    "X_te": X_te,    "sample_input": X_te[:1]},
    ]
    models_config = [c for c in models_config if not c.get("skip", False)]

    if args.dry_run:
        print(f"\n[DRY-RUN] Dừng trước khi huấn luyện — không ghi gì.")
        print(f"  Nhãn học : {sub.as_text()}  ({sub.n} lớp)")
        print(f"  Dữ liệu  : Train {len(X_tr):,} | Val {len(X_va):,} | "
              f"Test {len(X_te):,} mẫu × {X_tr.shape[1]} đặc trưng")
        for cfg in models_config:
            if cfg["kind"] == "keras":
                m = cfg["builder"]()
                print(f"  {cfg['name']:<6} [Keras  ]: vào {m.input_shape} → "
                      f"{m.count_params():,} tham số (~{m.count_params()*4/1024:.1f} KB)")
            else:
                print(f"  {cfg['name']:<6} [sklearn]: (tham số phụ thuộc dữ liệu)")
        print(f"  Thư mục kết quả: {OUT_DIR}")
        return

    results = []
    cms = {}

    for cfg in models_config:
        mname = cfg["name"]
        print("\n" + "=" * 60)
        print(f"▶ BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH: {mname}")
        print("=" * 60)

        # ── Sklearn (SVM / RF / XGB) ──────────────────────────────────────────
        if cfg["kind"] == "sklearn":
            model = cfg["builder"](num_classes=sub.n)
            t_start = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t_start
            stopped_epoch = "-"
            n_params = "-"

            preds = model.predict(X_te)
            lat = measure_latency_sklearn(model, X_te[:1])

        # ── Keras (LSTM / GRU / CNN) ──────────────────────────────────────────
        else:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED)

            model = cfg["builder"]()
            model.compile(
                optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
            n_params = model.count_params()
            print(f"Kiến trúc {mname}: {n_params:,} tham số (~{n_params*4/1024:.1f} KB)")

            es = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
                restore_best_weights=True, verbose=1
            )
            t_start = time.perf_counter()
            history = model.fit(
                cfg["X_tr"], y_tr,
                validation_data=(cfg["X_va"], y_va),
                epochs=EPOCHS, batch_size=BATCH_SIZE,
                callbacks=[es], verbose=1,
                class_weight=class_weight
            )
            train_time = time.perf_counter() - t_start
            stopped_epoch = len(history.history["loss"])

            probs = model.predict(cfg["X_te"], batch_size=BATCH_SIZE, verbose=0)
            preds = np.argmax(probs, axis=1)
            lat = measure_latency_keras(model, cfg["sample_input"])

        # ── Tính chỉ số chung ─────────────────────────────────────────────────
        acc = accuracy_score(y_te, preds) * 100
        _, _, f1,   _ = precision_recall_fscore_support(y_te, preds, average="macro")
        _, _, f1_w, _ = precision_recall_fscore_support(y_te, preds, average="weighted")
        cm = confusion_matrix(y_te, preds)
        cms[mname] = cm

        class_accs = {}
        for c_idx, c_name in enumerate(sub.names):
            total_c = np.sum(y_te == c_idx)
            class_accs[c_name] = (cm[c_idx, c_idx] / total_c * 100) if total_c else 0.0

        print(f"→ Kết quả {mname}:")
        print(f"   Accuracy:        {acc:.2f}%")
        print(f"   Macro F1-score:  {f1*100:.2f}%")
        for c_name, c_acc in class_accs.items():
            print(f"   {c_name + ' Acc:':<17}{c_acc:.2f}%")
        print(f"   Latency:         {lat:.3f} ms / sample")
        print(f"   Train time:      {train_time:.1f} s"
              + (f" ({stopped_epoch} epochs)" if stopped_epoch != "-" else ""))

        row = {
            "Model":           mname,
            "Accuracy (%)":    round(acc, 2),
            "Macro F1 (%)":    round(f1 * 100, 2),
            "Weighted F1 (%)": round(f1_w * 100, 2),
        }
        for c_name, c_acc in class_accs.items():
            row[f"{c_name} Acc (%)"] = round(c_acc, 2)
        row.update({
            "Params":         n_params,
            "Latency (ms)":   round(lat, 3),
            "Train Time (s)": round(train_time, 1),
            "Epochs":         stopped_epoch,
        })
        results.append(row)

    df_res = pd.DataFrame(results)
    use_static = (TEST_SOURCE == "static")
    df_res.insert(0, "Split",      "static-test" if use_static else SPLIT_MODE)
    df_res.insert(1, "Test source", "static (đo tĩnh)" if use_static else "dynamic (đo động)")
    df_res.insert(2, "N features", X_all.shape[1])
    df_res.insert(3, "Labels", sub.as_text())
    df_res.insert(4, "N classes", sub.n)
    csv_path = OUT_DIR / "comparison_results.csv"
    df_res.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP SO SÁNH 6 MÔ HÌNH: SVM, RF, XGB, LSTM, GRU, CNN")
    print("=" * 80)
    print(df_res.to_string(index=False))
    print("=" * 80)

    # ── Vẽ biểu đồ so sánh ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Biểu đồ 1: Overall Accuracy & Macro F1
    x = np.arange(len(df_res))
    width = 0.35
    axes[0].bar(x - width/2, df_res["Accuracy (%)"], width, label="Accuracy (%)", color="#1f77b4")
    axes[0].bar(x + width/2, df_res["Macro F1 (%)"], width, label="Macro F1 (%)", color="#ff7f0e")
    axes[0].set_ylabel("Tỉ lệ (%)", fontsize=11)
    axes[0].set_title("Độ chính xác và Macro F1 giữa các mô hình", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_res["Model"], fontsize=10, rotation=15)
    axes[0].set_ylim(*bar_ylim([df_res["Accuracy (%)"], df_res["Macro F1 (%)"]]))
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)
    for i in range(len(df_res)):
        axes[0].text(x[i] - width/2, df_res["Accuracy (%)"].iloc[i] + 0.3, f"{df_res['Accuracy (%)'].iloc[i]:.2f}%", ha='center', fontsize=8)
        axes[0].text(x[i] + width/2, df_res["Macro F1 (%)"].iloc[i] + 0.3, f"{df_res['Macro F1 (%)'].iloc[i]:.2f}%", ha='center', fontsize=8)

    # Biểu đồ 2: Per-class Accuracy
    per_class_cols = [f"{c} Acc (%)" for c in sub.names]
    width_c = 0.8 / sub.n
    offsets = (np.arange(sub.n) - (sub.n - 1) / 2) * width_c
    for k, (c_name, col) in enumerate(zip(sub.names, per_class_cols)):
        axes[1].bar(x + offsets[k], df_res[col], width_c, label=c_name,
                    color=CLASS_COLORS[k % len(CLASS_COLORS)])
        for i in range(len(df_res)):
            axes[1].text(x[i] + offsets[k], df_res[col].iloc[i] + 0.3,
                         f"{df_res[col].iloc[i]:.1f}%", ha='center', fontsize=7)
    axes[1].set_ylabel("Tỉ lệ (%)", fontsize=11)
    axes[1].set_title(f"Độ chính xác trên từng nhãn ({', '.join(sub.names)})",
                      fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_res["Model"], fontsize=10, rotation=15)
    axes[1].set_ylim(*bar_ylim([df_res[c] for c in per_class_cols]))
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    chart_path = OUT_DIR / "comparison_chart.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Biểu đồ 3: Confusion matrices
    n_models = len(models_config)
    fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 4.2))
    if n_models == 1:
        axes = [axes]
    for ax, (mname, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=sub.names, yticklabels=sub.names, ax=ax,
                    annot_kws={"size": 10})
        ax.set_title(f"CM: {mname}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    cm_path = OUT_DIR / "confusion_matrices_all.png"
    plt.savefig(cm_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nĐã lưu kết quả:")
    print(f"  - CSV: {csv_path}")
    print(f"  - Biểu đồ so sánh: {chart_path}")
    print(f"  - Confusion matrices: {cm_path}")

if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(f"\n[LỖI] {e}", file=sys.stderr)
        sys.exit(2)
