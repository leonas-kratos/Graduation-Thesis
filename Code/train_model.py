"""
train_model.py
==============
Gộp bộ dữ liệu ĐỘNG trong Data/ (LOS_315G2, BOARD_315G2, GLASS_315G2, NLOS_315G2, TABLE_315G2):
  - Tự dò mọi file CSV trong Data/ và LOẠI BỎ hoàn toàn các file đo tĩnh (*Static*)
  - Trích xuất 50 đặc trưng CIR theo cửa sổ FP: CIR[FP_IDX-2 .. FP_IDX+47]
  - Phân chia 60% Train, 20% Val, 20% Test
  - Xáo trộn thứ tự bên trong từng tập
  - Huấn luyện mô hình Tiny 1D-CNN / Depthwise 1D-CNN (<10k tham số ~ 34-39 KB như trong eval moving track) hoặc GRU
  - Tuỳ chọn --labels: chỉ học một TẬP CON các nhãn (ví dụ --labels 0,3 = LOS và Wall)
  - Tuỳ chọn --arch: chọn kiến trúc {"depthwise_cnn", "cnn", "gru"} (mặc định: depthwise_cnn)
  - Đánh giá độ chính xác (Accuracy, Precision, Recall, F1, Confusion Matrix, Latency)
  - Lưu kết quả vào result/<chế độ chia>_<arch>/

Hai chế độ chia tập (SPLIT_MODE):
  - "block"  : mỗi file cắt thành 3 khối LIÊN TỤC theo thứ tự thời gian
               (60% đầu → Train, 20% giữa → Val, 20% cuối → Test).
  - "random" : shuffle toàn bộ rồi chia stratified (cách cũ).
"""

import argparse
import os
import sys
import re
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, classification_report
)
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

# ── Nạp dữ liệu & chia tập: do split_io.py sở hữu ─────────────────────────────
from split_io import (
    SPLIT_DIR,
    LABEL_NAMES, STATIC_PATTERN,
    SPLIT_RATIOS, SPLIT_RATIOS_STATIC_TEST,
    N_CIR, FP_OFFSET_PRE, FP_OFFSET_POST, MAX_CIR_IDX,
    PHY_COLS, N_PHY, USE_PHY, N_IN, PHY_TAG,
    NUM_CLASSES, CLASS_NAMES, DATA_FILES, SKIPPED_STATIC,
    N_SESSIONS, SESS_TAG, rel_data_path,
    LabelSubset, parse_labels, subset_payload, remap_class_weight,
    split_path, load_split,
)

# ── Chọn phép chia nào (đã đóng băng sẵn trong Data/splits/) ──────────────────
SPLIT_MODE   = "random"   # "block" = chia khối liên tục | "random" = shuffle rồi chia stratified

# ── Tập test ──────────────────────────────────────────────────────────────────
TEST_SOURCE  = "dynamic"  # "dynamic" = 20% cuối phiên động | "static" = test trên file tĩnh

# ── Thư mục kết quả ───────────────────────────────────────────────────────────
def mode_name(sub, arch="depthwise_cnn"):
    """Tên thư mục kết quả cho tập nhãn ``sub`` và kiến trúc ``arch``."""
    if TEST_SOURCE == "static":
        return f"statictest{PHY_TAG}_{arch}{sub.tag}"
    return f"combined_{NUM_CLASSES}files{SESS_TAG}_{SPLIT_MODE}{PHY_TAG}_{arch}{sub.tag}"

# ── Siêu tham số mô hình ──────────────────────────────────────────────────────
DROPOUT      = 0.2
L2_REG       = 0
BATCH_SIZE   = 256
EPOCHS       = 200
LR           = 1e-3
ES_PAT       = 15

CLASS_WEIGHT = None


# ══════════════════════════════════════════════════════════════════════════════
# Định nghĩa mô hình (Quy mô Tiny ~ 8.7k - 9.8k tham số đồng bộ với Moving eval)
# ══════════════════════════════════════════════════════════════════════════════
def build_depthwise_cnn(input_dim=N_IN, num_classes=None):
    """Tiny Depthwise Separable 1D-CNN (~8.7k tham số, ~34 KB)."""
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    inp = tf.keras.Input(shape=(input_dim, 1), name="cir_input")
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None

    # Khối 1: Leading edge
    x = tf.keras.layers.SeparableConv1D(
        filters=16, kernel_size=5, padding="same",
        depthwise_regularizer=reg, pointwise_regularizer=reg, name="sep_conv1"
    )(inp)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    # Khối 2: Multipath
    x = tf.keras.layers.SeparableConv1D(
        filters=32, kernel_size=3, padding="same",
        depthwise_regularizer=reg, pointwise_regularizer=reg, name="sep_conv2"
    )(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    # Nén không gian (7 x 32 = 224 chiều)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool3")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)

    # Tầng ẩn trích xuất đặc trưng
    x = tf.keras.layers.Dense(32, kernel_regularizer=reg, name="dense1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="drop")(x)
    feat = tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=reg, name="latent_feat")(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="output")(feat)
    return tf.keras.Model(inp, out, name=f"Tiny_Depthwise_CNN_{num_classes}classes")


def build_cnn(input_dim=N_IN, num_classes=None):
    """Tiny Standard 1D-CNN (~9.8k tham số, ~38 KB) - chuẩn kiến trúc eval moving track."""
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    inp = tf.keras.Input(shape=(input_dim, 1), name="cir_input")
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None

    # Khối 1: Leading edge
    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same", kernel_regularizer=reg, name="conv1")(inp)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    # Khối 2: Multipath
    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", kernel_regularizer=reg, name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    # Nén không gian (7 x 32 = 224 chiều)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool3")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)

    # Tầng ẩn trích xuất đặc trưng
    x = tf.keras.layers.Dense(32, kernel_regularizer=reg, name="dense1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="drop")(x)
    feat = tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=reg, name="latent_feat")(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="output")(feat)
    return tf.keras.Model(inp, out, name=f"Tiny_CNN_{num_classes}classes")


def build_gru(input_dim=N_IN, num_classes=None):
    """Tiny GRU (~6.1k tham số, ~24 KB)."""
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    inp = tf.keras.Input(shape=(input_dim, 1), name="cir_input")
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None

    x = tf.keras.layers.GRU(32, return_sequences=True, name="gru_1")(inp)
    x = tf.keras.layers.Dropout(DROPOUT, name="gru_drop_1")(x)
    x = tf.keras.layers.GRU(16, return_sequences=False, name="gru_2")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="gru_drop_2")(x)

    feat = tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=reg, name="latent_feat")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="output")(feat)
    return tf.keras.Model(inp, out, name=f"Tiny_GRU_{num_classes}classes")


def get_model(arch: str, input_dim: int = N_IN, num_classes: int = None):
    arch = arch.lower()
    if arch == "depthwise_cnn":
        return build_depthwise_cnn(input_dim=input_dim, num_classes=num_classes)
    elif arch == "cnn":
        return build_cnn(input_dim=input_dim, num_classes=num_classes)
    elif arch == "gru":
        return build_gru(input_dim=input_dim, num_classes=num_classes)
    else:
        raise ValueError(f"Kiến trúc không hỗ trợ: '{arch}'. Hỗ trợ 'depthwise_cnn', 'cnn', hoặc 'gru'.")


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def measure_latency_keras(model, sample_input, n_iters=300):
    for _ in range(30):
        _ = model(sample_input, training=False)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model(sample_input, training=False)
    return (time.perf_counter() - t0) / n_iters * 1000


def plot_confusion_matrix(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                annot_kws={"size": 11})
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Huấn luyện mô hình Tiny (Depthwise CNN, CNN, GRU) trên cửa sổ CIR đã đóng băng.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Ví dụ:
  python3 Code/train_model.py                           # Depthwise CNN (~8.7k params)
  python3 Code/train_model.py --arch cnn                # Standard CNN (~9.8k params)
  python3 Code/train_model.py --arch gru                # GRU (~6.1k params)
  python3 Code/train_model.py --labels 0,3              # chỉ LOS (0) và Wall (3)
  python3 Code/train_model.py --dry-run                 # xem trước kiến trúc & kích thước
""")
    ap.add_argument("-a", "--arch", default="depthwise_cnn", choices=["depthwise_cnn", "cnn", "gru"],
                    help="Kiến trúc mạng: 'depthwise_cnn' (mặc định), 'cnn', hoặc 'gru'")
    ap.add_argument("-l", "--labels", default=None, metavar="DS",
                    help="Danh sách nhãn muốn dự đoán, cách nhau bằng dấu phẩy "
                         "(ví dụ 0,3,4). Bỏ trống = học đủ bộ nhãn.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nạp dữ liệu, lọc theo --labels và dựng mô hình để kiểm tra "
                         "kích thước đầu ra, rồi thoát — không huấn luyện, không ghi kết quả")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    arch = args.arch
    sub  = LabelSubset(parse_labels(args.labels))
    class_weight = remap_class_weight(CLASS_WEIGHT, sub)

    MODE    = mode_name(sub, arch=arch)
    OUT_DIR = RESULT_DIR / MODE
    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    file_names = " + ".join(rel_data_path(p) for p, _, _ in DATA_FILES)
    feat_desc = (f"50 MẪU CIR + {N_PHY} ĐẶC TRƯNG VẬT LÝ (={N_IN}D)" if USE_PHY
                 else "50 MẪU CIR")
    src = (f"{NUM_CLASSES} LỚP / {N_SESSIONS} PHIÊN ĐO" if N_SESSIONS != NUM_CLASSES
           else f"{NUM_CLASSES} FILE")
    print("=" * 80)
    print(f"MÔ HÌNH: {arch.upper()} | {src}: {file_names}")
    print(f"ĐẦU VÀO: {feat_desc} | CỬA SỔ FP -{FP_OFFSET_PRE}..+{FP_OFFSET_POST-1}")
    print(f"TẬP TEST: {TEST_SOURCE.upper()}")
    print(f"NHÃN HỌC: {sub.n}/{NUM_CLASSES} lớp — {sub.as_text()}")
    print(f"TRỌNG SỐ LỚP: {class_weight if class_weight else 'không dùng (đều = 1,0)'}")
    print(f"THƯ MỤC KẾT QUẢ: {OUT_DIR}")
    print("=" * 80)

    # ── 1. Đọc phép chia ĐÃ ĐÓNG BĂNG từ Data/splits/*.npz ─────────────────
    print("\n[BƯỚC 1: ĐỌC PHÉP CHIA ĐÃ ĐÓNG BĂNG]")
    if SKIPPED_STATIC and TEST_SOURCE != "static":
        print(f"  (Bỏ qua {len(SKIPPED_STATIC)} file đo tĩnh: {', '.join(SKIPPED_STATIC)})")
    spath = split_path(SPLIT_MODE, TEST_SOURCE)
    payload = load_split(spath, SPLIT_MODE, TEST_SOURCE)
    if not sub.is_full:
        payload = subset_payload(payload, sub)
    X_tr_raw, y_tr = payload["X_tr"], payload["y_tr"]
    X_va_raw, y_va = payload["X_va"], payload["y_va"]
    X_te_raw, y_te = payload["X_te"], payload["y_te"]
    assert X_tr_raw.shape[1] == N_IN, \
        f"Đầu vào phải có {N_IN} đặc trưng, npz đang có {X_tr_raw.shape[1]}"

    _x = [X_tr_raw, X_va_raw] + ([X_te_raw] if TEST_SOURCE == "dynamic" else [])
    _y = [y_tr, y_va] + ([y_te] if TEST_SOURCE == "dynamic" else [])
    X_all, y_all = np.concatenate(_x, axis=0), np.concatenate(_y, axis=0)

    print(f"\n  • {N_CIR} mẫu CIR (cửa sổ FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1})")
    if USE_PHY:
        print(f"  • {N_PHY} đặc trưng vật lý: {', '.join(PHY_COLS)}")
    for c, cname in enumerate(sub.names):
        print(f"  Nhãn {cname}: {(y_all == c).sum():,} mẫu")

    # ── 2. Chuẩn hoá — CHỈ fit trên tập Train ─────────────────────────────
    print("\n[BƯỚC 2: CHUẨN HOÁ] StandardScaler chỉ fit trên tập Train")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_va = scaler.transform(X_va_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    # Chuyển sang định dạng 3D (N, N_IN, 1) cho Conv1D / GRU
    X_tr_3d = np.expand_dims(X_tr, axis=-1)
    X_va_3d = np.expand_dims(X_va, axis=-1)
    X_te_3d = np.expand_dims(X_te, axis=-1)

    # ── 3. Dựng mô hình ───────────────────────────────────────────────────
    print(f"\n[BƯỚC 3: DỰNG MÔ HÌNH {arch.upper()}]")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = get_model(arch, input_dim=N_IN, num_classes=sub.n)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    if args.dry_run:
        print(f"\n[DRY-RUN] Dừng trước khi huấn luyện — không ghi dữ liệu.")
        print(f"  Đầu vào mô hình: {model.input_shape}")
        print(f"  Đầu ra mô hình : {model.output_shape} → {sub.n} lớp ({sub.as_text()})")
        print(f"  Số tham số     : {model.count_params():,} (~{model.count_params()*4/1024:.1f} KB)")
        print(f"  Thư mục kết quả: {OUT_DIR}")
        return

    # ── 4. Huấn luyện ─────────────────────────────────────────────────────
    print(f"\n[BƯỚC 4: HUẤN LUYỆN] Batch={BATCH_SIZE}, Epochs={EPOCHS}")
    cbs = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
        restore_best_weights=True, verbose=1
    )]
    t_start = time.perf_counter()
    history = model.fit(
        X_tr_3d, y_tr, validation_data=(X_va_3d, y_va),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=1,
        class_weight=class_weight
    )
    train_time = time.perf_counter() - t_start
    stopped_epoch = len(history.history["loss"])

    # Đánh giá Keras Float32
    preds_probs = model.predict(X_te_3d, batch_size=BATCH_SIZE, verbose=0)
    preds = np.argmax(preds_probs, axis=1)
    acc = accuracy_score(y_te, preds) * 100
    print(f"\n{arch.upper()} Test Accuracy: {acc:.2f}% (huấn luyện trong {train_time:.1f}s, {stopped_epoch} epochs)")

    # Lưu trọng số mô hình Keras
    model_save_path = OUT_DIR / f"{arch}_{MODE}.keras"
    model.save(model_save_path)

    # Đo độ trễ suy luận
    lat = measure_latency_keras(model, X_te_3d[:1])

    # ── 5. Báo cáo chi tiết từng nhãn ─────────────────────────────────────
    print("\n[BƯỚC 5: BÁO CÁO KẾT QUẢ VÀ TẠO BIỂU ĐỒ]")
    cm = confusion_matrix(y_te, preds)
    rep = classification_report(y_te, preds, target_names=sub.names, digits=4, output_dict=True)

    total_test = len(y_te)
    total_corr = int((preds == y_te).sum())

    rows = []
    for c_idx, c_name in enumerate(sub.names):
        sup = int(rep[c_name]["support"])
        corr = int(cm[c_idx, c_idx])
        rows.append({
            "Label":         c_name,
            "Support":       sup,
            "Correct":       f"{corr}/{sup}",
            "Accuracy (%)":  round(corr / sup * 100, 2),
            "Precision (%)": round(rep[c_name]["precision"] * 100, 2),
            "Recall (%)":    round(rep[c_name]["recall"]    * 100, 2),
            "F1 (%)":        round(rep[c_name]["f1-score"]  * 100, 2),
        })

    rows.append({
        "Label": "Overall (Total)", "Support": total_test,
        "Correct":       f"{total_corr}/{total_test}",
        "Accuracy (%)":  round(acc, 2),
        "Precision (%)": round(rep["weighted avg"]["precision"] * 100, 2),
        "Recall (%)":    round(rep["weighted avg"]["recall"]    * 100, 2),
        "F1 (%)":        round(rep["weighted avg"]["f1-score"]  * 100, 2),
    })
    rows.append({
        "Label": "Macro Avg", "Support": total_test,
        "Correct":       "-",
        "Accuracy (%)":  round(np.mean([r["Accuracy (%)"]  for r in rows[:sub.n]]), 2),
        "Precision (%)": round(rep["macro avg"]["precision"] * 100, 2),
        "Recall (%)":    round(rep["macro avg"]["recall"]    * 100, 2),
        "F1 (%)":        round(rep["macro avg"]["f1-score"]  * 100, 2),
    })

    df_per_label = pd.DataFrame(rows)
    df_per_label.to_csv(OUT_DIR / "per_label_metrics.csv", index=False)

    plot_confusion_matrix(cm, sub.names,
        f"Confusion Matrix ({arch.upper()}) – {MODE}", OUT_DIR / f"cm_{MODE}.png")

    # ── 6. Summary text & CSV ─────────────────────────────────────────────
    ratios = payload.get("meta", {}).get(
        "ratios", SPLIT_RATIOS_STATIC_TEST if TEST_SOURCE == "static" else SPLIT_RATIOS
    )
    if TEST_SOURCE == "static":
        split_desc = (f"Train+Val trên toàn bộ dữ liệu động ({int(ratios[0]*100)}/"
                      f"{int(ratios[1]*100)}) → TEST TRÊN TẬP ĐO TĨNH")
    elif SPLIT_MODE == "block":
        split_desc = (f"Chia khối liên tục {int(ratios[0]*100)}/{int(ratios[1]*100)}/{int(ratios[2]*100)} theo từng phiên đo "
                      "(test = đoạn cuối, không kề mẫu train)")
    else:
        split_desc = f"Shuffle toàn bộ rồi chia {int(ratios[0]*100)}/{int(ratios[1]*100)}/{int(ratios[2]*100)} (stratified)"

    feat_desc = (f"{N_CIR} mẫu CIR + {N_PHY} đặc trưng vật lý = {N_IN} chiều "
                 f"({', '.join(PHY_COLS)})" if USE_PHY else f"{N_CIR} mẫu CIR")
    n_train = len(y_tr)
    n_val   = len(y_va)
    n_test  = len(y_te)

    summary_text = f"""
================================================================================
KẾT QUẢ: {arch.upper()} | {MODE.upper()} | {len(X_all):,} MẪU ĐỘNG | CỬA SỔ CIR: FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1}
================================================================================
Kiến trúc: {arch.upper()} ({model.count_params():,} tham số, ~{model.count_params()*4/1024:.1f} KB)
Quy trình: Gộp {N_SESSIONS} phiên đo động / {NUM_CLASSES} lớp (bỏ qua file đo tĩnh) → {split_desc}
Tập nhãn học: {sub.as_text()}  ({sub.n}/{NUM_CLASSES} lớp)
Đầu vào ({N_IN} chiều): {feat_desc}
Kích thước: Train {n_train:,} | Val {n_val:,} | Test {n_test:,}
  (Test lấy từ: {'các file đo TĨNH' if TEST_SOURCE == 'static' else '20% cuối mỗi phiên động'})

ĐỘ CHÍNH XÁC TỪNG NHÃN:
{'-' * 80}
"""
    for r in rows[:sub.n]:
        summary_text += (
            f"  {r['Label']:<12}: "
            f"Đúng: {r['Correct']:>10} ({r['Accuracy (%)']:>6.2f}%)  |  "
            f"Prec: {r['Precision (%)']:>6.2f}%  Rec: {r['Recall (%)']:>6.2f}%  F1: {r['F1 (%)']:>6.2f}%\n"
        )
    summary_text += f"""{'-' * 80}
Overall: Đúng {total_corr}/{total_test} ({acc:.2f}%)
Macro-F1: {rep['macro avg']['f1-score']*100:.2f}%
Weighted-F1: {rep['weighted avg']['f1-score']*100:.2f}%
Latency (CPU): {lat:.3f} ms / sample
Train time: {train_time:.1f} s ({stopped_epoch} epochs)
Model file: {model_save_path.name}

Ma trận nhầm lẫn:
{cm}

Chi tiết từng nhãn:
{df_per_label.to_string(index=False)}
================================================================================
"""
    (OUT_DIR / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    entry = {
        "dataset":        MODE,
        "arch":           arch,
        "split_mode":     SPLIT_MODE,
        "test_source":    TEST_SOURCE,
        "labels":         sub.as_text(),
        "n_classes":      sub.n,
        "files":          " + ".join(rel_data_path(f) for f, _, _ in DATA_FILES),
        "fp_window":      f"FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1}",
        "n_samples":      len(X_all),
        "n_train":        n_train,
        "n_val":          n_val,
        "n_test":         n_test,
        "n_features":     X_all.shape[1],
        "feature_set":    ("CIR50 + " + " + ".join(PHY_COLS)) if USE_PHY else "CIR50",
        "params":         model.count_params(),
        "accuracy":       round(acc, 2),
        "macro_f1":       round(rep["macro avg"]["f1-score"] * 100, 2),
        "weighted_f1":    round(rep["weighted avg"]["f1-score"] * 100, 2),
        "lat_ms":         round(lat, 3),
        "epochs":         stopped_epoch,
        "train_time_s":   round(train_time, 1),
    }
    pd.DataFrame([entry]).to_csv(OUT_DIR / "summary.csv", index=False)

    print(f"\nHoàn thành! Kết quả lưu tại: {OUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        print(f"\n[LỖI] {e}", file=sys.stderr)
        sys.exit(2)
