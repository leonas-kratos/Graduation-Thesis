"""
run_combined_3files.py
======================
Gộp 3 bộ dữ liệu (BOARD.csv, GLASS_315G2.csv, LOS_315G2.csv):
  - Trích xuất 50 đặc trưng CIR theo cửa sổ FP: CIR[FP_IDX-2 .. FP_IDX+47]
  - Shuffle toàn bộ dữ liệu
  - Phân chia 60% Train, 20% Val, 20% Test (stratified)
  - Huấn luyện SPaG-Net multi-class (3 nhãn: LOS, Board, Glass)
  - Gập mô hình (Folded SPaG-Net)
  - Lượng hóa Full-Integer INT8 PTQ
  - Lưu kết quả vào result/combined_3files/
"""

import os
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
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
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "../Data"
RESULT_DIR = BASE_DIR / "../result"
OUT_DIR    = RESULT_DIR / "combined_3files"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Cấu hình dữ liệu ──────────────────────────────────────────────────────────
# Mỗi tuple: (file_csv, label_int, tên_hiển_thị)
DATA_FILES = [
    ("LOS_315G2.csv",   0, "LOS"),
    ("BOARD.csv",       1, "Board"),
    ("GLASS_315G2.csv", 2, "Glass"),
]
NUM_CLASSES  = 3
CLASS_NAMES  = ["0: LOS", "1: Board", "2: Glass"]

# Cửa sổ CIR quanh First Path: [FP_IDX - FP_OFFSET_PRE .. FP_IDX + FP_OFFSET_POST)
N_CIR          = 50
FP_OFFSET_PRE  = 2   # lấy 2 mẫu trước FP
FP_OFFSET_POST = 48  # lấy 48 mẫu từ FP trở đi  → tổng = 2+48 = 50
MAX_CIR_IDX    = 1015  # CIR0..CIR1015

# ── Siêu tham số mô hình ──────────────────────────────────────────────────────
PCA_N        = 50
L1_GATE      = 1e-2
GATE_OPEN_THR = 0.10
HIDDEN       = [64, 64, 32]
DROPOUT      = 0.25
BATCH_SIZE   = 256
EPOCHS       = 200
LR           = 1e-3
ES_PAT       = 25
CALIB_N      = 500
MODE         = "combined_3files"


# ══════════════════════════════════════════════════════════════════════════════
# Hàm trích xuất CIR theo cửa sổ FP
# ══════════════════════════════════════════════════════════════════════════════
def extract_fp_window(df: pd.DataFrame) -> np.ndarray:
    """
    Với mỗi dòng trong df:
      - Đọc FP_IDX (index first-path trong mảng CIR)
      - Lấy cửa sổ CIR[fp-2 .. fp+47] (50 mẫu)
      - Clamp chỉ số vào [0, MAX_CIR_IDX]
    Trả về mảng shape (N, 50) kiểu float32.
    """
    # Lấy toàn bộ 1016 cột CIR thành ma trận numpy một lần (nhanh hơn loop)
    all_cir_cols = [f"CIR{i}" for i in range(MAX_CIR_IDX + 1)]
    cir_matrix = df[all_cir_cols].values.astype(np.float32)  # (N, 1016)
    fp_indices = df["FP_IDX"].values.astype(int)              # (N,)

    N = len(df)
    X = np.empty((N, N_CIR), dtype=np.float32)

    for row in range(N):
        fp = fp_indices[row]
        start = max(fp - FP_OFFSET_PRE, 0)
        end   = start + N_CIR
        # Nếu end vượt quá biên, dịch cửa sổ về phía trái
        if end > MAX_CIR_IDX + 1:
            end   = MAX_CIR_IDX + 1
            start = end - N_CIR
        X[row] = cir_matrix[row, start:end]

    return X


# ══════════════════════════════════════════════════════════════════════════════
# Load từng file
# ══════════════════════════════════════════════════════════════════════════════
def load_file(csv_path: Path, label_int: int, display_name: str):
    """
    Đọc file CSV, trích xuất cửa sổ CIR 50 mẫu quanh FP_IDX,
    trả về (X, y) với y = label_int cho toàn bộ file
    (ưu tiên dùng cột LABEL nếu có, ngược lại gán label_int).
    """
    print(f"  Đang đọc {csv_path.name} ...")
    df = pd.read_csv(csv_path)

    # Kiểm tra cột bắt buộc
    if "FP_IDX" not in df.columns:
        raise KeyError(f"Thiếu cột FP_IDX trong {csv_path.name}")
    if not all(f"CIR{i}" in df.columns for i in range(MAX_CIR_IDX + 1)):
        raise KeyError(f"Thiếu các cột CIR0..CIR{MAX_CIR_IDX} trong {csv_path.name}")

    X = extract_fp_window(df)

    # Xác định nhãn
    label_col = None
    for cand in ["LABEL", "Label", "label", "target", "y"]:
        if cand in df.columns:
            label_col = cand
            break

    if label_col is not None:
        y = df[label_col].values.astype(np.int64)
        # Nếu nhãn trong file không khớp với label_int ta mong đợi, cảnh báo
        unique_labels = np.unique(y)
        print(f"    → {len(X):,} mẫu | Nhãn từ cột '{label_col}': {unique_labels.tolist()}")
    else:
        y = np.full(len(X), label_int, dtype=np.int64)
        print(f"    → {len(X):,} mẫu | Không có cột nhãn, gán label = {label_int} ({display_name})")

    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# Định nghĩa mô hình
# ══════════════════════════════════════════════════════════════════════════════
@tf.keras.utils.register_keras_serializable(package="custom")
class PCAGate(tf.keras.layers.Layer):
    def __init__(self, n, l1=0.0, **kw):
        super().__init__(**kw)
        self.n  = n
        self.l1 = l1

    def build(self, _):
        self.g = self.add_weight(
            shape=(self.n,), initializer="ones", trainable=True, name="gate"
        )

    def call(self, x, training=None):
        if training and self.l1 > 0:
            self.add_loss(self.l1 * tf.reduce_sum(tf.abs(self.g)))
        return x * self.g

    def get_config(self):
        c = super().get_config()
        c.update({"n": self.n, "l1": self.l1})
        return c


def build_spag_net(p_matrix):
    inp  = tf.keras.Input(shape=(N_CIR,), name="cir_raw")
    pl   = tf.keras.layers.Dense(PCA_N, use_bias=False, name="pca_projection", trainable=False)(inp)
    gated = PCAGate(PCA_N, l1=L1_GATE, name="pca_gate")(pl)
    x = gated
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    m   = tf.keras.Model(inp, out, name="SPaG_Net_3files")
    m.get_layer("pca_projection").set_weights([p_matrix])
    return m


def build_folded_net():
    inp = tf.keras.Input(shape=(N_CIR,), name="cir_raw")
    x   = inp
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    return tf.keras.Model(inp, out, name="SPaG_Net_Folded_3files")


# ══════════════════════════════════════════════════════════════════════════════
# TFLite helpers
# ══════════════════════════════════════════════════════════════════════════════
def eval_tflite(tflite_bytes, x_test):
    it  = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    ind  = it.get_input_details()
    outd = it.get_output_details()
    preds = []
    for x in x_test:
        it.set_tensor(ind[0]["index"], x.reshape(1, -1).astype(ind[0]["dtype"]))
        it.invoke()
        preds.append(int(np.argmax(it.get_tensor(outd[0]["index"]))))
    return np.array(preds)


def measure_latency_ms(tflite_bytes, x_sample, n_iters=300):
    it  = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    ind = it.get_input_details()
    xin = x_sample.reshape(1, -1).astype(ind[0]["dtype"])
    for _ in range(50):
        it.set_tensor(ind[0]["index"], xin); it.invoke()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        it.set_tensor(ind[0]["index"], xin); it.invoke()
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
def main():
    print("=" * 80)
    print("SPaG-Net | 3 FILES: BOARD + GLASS + LOS | CỬA SỔ FP -2..+47 (50 MẪU)")
    print("=" * 80)

    # ── 1. Đọc & gộp 3 file ───────────────────────────────────────────────
    print("\n[BƯỚC 1: ĐỌC DỮ LIỆU]")
    Xs, ys = [], []
    for fname, label_int, display in DATA_FILES:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {fpath}")
        X_f, y_f = load_file(fpath, label_int, display)
        Xs.append(X_f)
        ys.append(y_f)

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    print(f"\nĐã gộp 3 file: tổng {len(X_all):,} mẫu, {N_CIR} đặc trưng CIR (cửa sổ FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1})")
    for c, cname in enumerate(CLASS_NAMES):
        print(f"  Nhãn {cname}: {(y_all == c).sum():,} mẫu")

    # ── 2. Shuffle ────────────────────────────────────────────────────────
    print(f"\n[BƯỚC 2: SHUFFLE] seed={SEED}")
    rng  = np.random.RandomState(SEED)
    perm = rng.permutation(len(y_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    # ── 3. Phân chia 60/20/20 stratified ─────────────────────────────────
    print("\n[BƯỚC 3: SPLIT 60/20/20 stratified]")
    idx_all = np.arange(len(y_all))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.40, random_state=SEED, stratify=y_all)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=y_all[idx_tmp])
    print(f"  Train: {len(idx_tr):,} mẫu (60%)")
    print(f"  Val:   {len(idx_va):,} mẫu (20%)")
    print(f"  Test:  {len(idx_te):,} mẫu (20%)")

    # ── 4. Chuẩn hoá ──────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_all[idx_tr]).astype(np.float32)
    X_va = scaler.transform(X_all[idx_va]).astype(np.float32)
    X_te = scaler.transform(X_all[idx_te]).astype(np.float32)
    y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]

    # ── 5. PCA ────────────────────────────────────────────────────────────
    print(f"\n[BƯỚC 4: PCA] Học {PCA_N} components trên tập Train...")
    pca = PCA(n_components=PCA_N, random_state=SEED)
    pca.fit(X_tr)
    P_matrix = pca.components_.T.astype(np.float32)

    # ── 6. Huấn luyện SPaG-Net ────────────────────────────────────────────
    print(f"\n[BƯỚC 5: HUẤN LUYỆN] Batch={BATCH_SIZE}, Epochs={EPOCHS}")
    tf.keras.backend.clear_session()
    model = build_spag_net(P_matrix)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    cbs = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
        restore_best_weights=True, verbose=1
    )]
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=1)

    preds_spag = np.argmax(model.predict(X_te, verbose=0), axis=1)
    acc_spag   = accuracy_score(y_te, preds_spag) * 100
    print(f"\nSPaG-Net F32 Test Accuracy: {acc_spag:.2f}%")

    # ── 7. Gate analysis ──────────────────────────────────────────────────
    g_signed = model.get_layer("pca_gate").get_weights()[0].astype(np.float32)
    g_abs    = np.abs(g_signed)
    n_open   = int((g_abs / (g_abs.max() + 1e-12) > GATE_OPEN_THR).sum())
    print(f"PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{PCA_N}")

    # ── 8. Fold mô hình ───────────────────────────────────────────────────
    print("\n[BƯỚC 6: FOLD MODEL]")
    folded = build_folded_net()
    for i in range(1, len(HIDDEN) + 1):
        folded.get_layer(f"bn_{i}").set_weights(model.get_layer(f"bn_{i}").get_weights())
        if i >= 2:
            folded.get_layer(f"dense_{i}").set_weights(model.get_layer(f"dense_{i}").get_weights())
    folded.get_layer("output").set_weights(model.get_layer("output").get_weights())

    W1, b1  = model.get_layer("dense_1").get_weights()
    Pw      = model.get_layer("pca_projection").get_weights()[0]
    W1_fold = (Pw @ (g_signed[:, None] * W1)).astype(np.float32)
    folded.get_layer("dense_1").set_weights([W1_fold, b1])

    preds_fold = np.argmax(folded.predict(X_te, verbose=0), axis=1)
    acc_fold   = accuracy_score(y_te, preds_fold) * 100
    fold_delta = abs(acc_fold - acc_spag)
    print(f"Folded F32 Accuracy: {acc_fold:.2f}% | Fold delta: {fold_delta:.4f} pp")

    # ── 9. TFLite F32 & INT8 ──────────────────────────────────────────────
    print("\n[BƯỚC 7: TFLITE CONVERSION & EVAL]")
    conv_f32 = tf.lite.TFLiteConverter.from_keras_model(folded)
    conv_f32.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tfl_f32  = conv_f32.convert()
    (OUT_DIR / f"spagnet_folded_{MODE}_float32.tflite").write_bytes(tfl_f32)

    calib_idx = np.random.RandomState(SEED).choice(len(X_tr), size=min(CALIB_N, len(X_tr)), replace=False)
    X_calib   = X_tr[calib_idx].astype(np.float32)

    def rep_ds():
        for i in range(len(X_calib)):
            yield [X_calib[i:i+1]]

    conv_i8 = tf.lite.TFLiteConverter.from_keras_model(folded)
    conv_i8.optimizations            = [tf.lite.Optimize.DEFAULT]
    conv_i8.representative_dataset   = rep_ds
    conv_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_i8.inference_input_type     = tf.float32
    conv_i8.inference_output_type    = tf.float32
    tfl_i8  = conv_i8.convert()
    (OUT_DIR / f"spagnet_folded_{MODE}_int8.tflite").write_bytes(tfl_i8)

    print(f"Đánh giá INT8 trên {len(X_te):,} mẫu test...")
    preds_i8 = eval_tflite(tfl_i8, X_te)
    acc_i8   = accuracy_score(y_te, preds_i8) * 100
    print(f"INT8 Test Accuracy: {acc_i8:.2f}%")

    lat_f32 = measure_latency_ms(tfl_f32, X_te[0])
    lat_i8  = measure_latency_ms(tfl_i8,  X_te[0])
    size_f32_kb = len(tfl_f32) / 1024.0
    size_i8_kb  = len(tfl_i8)  / 1024.0

    # ── 10. Báo cáo chi tiết từng nhãn ───────────────────────────────────
    cm_fold = confusion_matrix(y_te, preds_fold)
    cm_i8   = confusion_matrix(y_te, preds_i8)
    rep_fold = classification_report(y_te, preds_fold, target_names=CLASS_NAMES, digits=4, output_dict=True)
    rep_i8   = classification_report(y_te, preds_i8,   target_names=CLASS_NAMES, digits=4, output_dict=True)

    total_test     = len(y_te)
    total_corr_f32 = int((preds_fold == y_te).sum())
    total_corr_i8  = int((preds_i8   == y_te).sum())

    rows = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        sup     = int(rep_fold[c_name]["support"])
        c_f32   = int(cm_fold[c_idx, c_idx])
        c_i8    = int(cm_i8[c_idx, c_idx])
        rows.append({
            "Label":              c_name,
            "Support":            sup,
            "F32_Correct":        f"{c_f32}/{sup}",
            "F32_Accuracy (%)":   round(c_f32 / sup * 100, 2),
            "INT8_Correct":       f"{c_i8}/{sup}",
            "INT8_Accuracy (%)":  round(c_i8  / sup * 100, 2),
            "F32_Precision (%)":  round(rep_fold[c_name]["precision"] * 100, 2),
            "F32_Recall (%)":     round(rep_fold[c_name]["recall"]    * 100, 2),
            "F32_F1 (%)":         round(rep_fold[c_name]["f1-score"]  * 100, 2),
            "INT8_Precision (%)": round(rep_i8[c_name]["precision"]   * 100, 2),
            "INT8_Recall (%)":    round(rep_i8[c_name]["recall"]      * 100, 2),
            "INT8_F1 (%)":        round(rep_i8[c_name]["f1-score"]    * 100, 2),
        })

    rows.append({
        "Label": "Overall (Total)", "Support": total_test,
        "F32_Correct":  f"{total_corr_f32}/{total_test}",
        "F32_Accuracy (%)":   round(acc_fold, 2),
        "INT8_Correct": f"{total_corr_i8}/{total_test}",
        "INT8_Accuracy (%)":  round(acc_i8, 2),
        "F32_Precision (%)":  round(rep_fold["weighted avg"]["precision"] * 100, 2),
        "F32_Recall (%)":     round(rep_fold["weighted avg"]["recall"]    * 100, 2),
        "F32_F1 (%)":         round(rep_fold["weighted avg"]["f1-score"]  * 100, 2),
        "INT8_Precision (%)": round(rep_i8["weighted avg"]["precision"]   * 100, 2),
        "INT8_Recall (%)":    round(rep_i8["weighted avg"]["recall"]      * 100, 2),
        "INT8_F1 (%)":        round(rep_i8["weighted avg"]["f1-score"]    * 100, 2),
    })
    rows.append({
        "Label": "Macro Avg", "Support": total_test,
        "F32_Correct": "-",
        "F32_Accuracy (%)":   round(np.mean([r["F32_Accuracy (%)"]  for r in rows[:NUM_CLASSES]]), 2),
        "INT8_Correct": "-",
        "INT8_Accuracy (%)":  round(np.mean([r["INT8_Accuracy (%)"] for r in rows[:NUM_CLASSES]]), 2),
        "F32_Precision (%)":  round(rep_fold["macro avg"]["precision"] * 100, 2),
        "F32_Recall (%)":     round(rep_fold["macro avg"]["recall"]    * 100, 2),
        "F32_F1 (%)":         round(rep_fold["macro avg"]["f1-score"]  * 100, 2),
        "INT8_Precision (%)": round(rep_i8["macro avg"]["precision"]   * 100, 2),
        "INT8_Recall (%)":    round(rep_i8["macro avg"]["recall"]      * 100, 2),
        "INT8_F1 (%)":        round(rep_i8["macro avg"]["f1-score"]    * 100, 2),
    })

    df_per_label = pd.DataFrame(rows)
    df_per_label.to_csv(OUT_DIR / "per_label_metrics.csv", index=False)

    plot_confusion_matrix(cm_fold, CLASS_NAMES,
        f"Confusion Matrix (F32 Folded) – {MODE}", OUT_DIR / f"cm_{MODE}_f32.png")
    plot_confusion_matrix(cm_i8, CLASS_NAMES,
        f"Confusion Matrix (INT8) – {MODE}",       OUT_DIR / f"cm_{MODE}_int8.png")

    # ── 11. Summary ───────────────────────────────────────────────────────
    summary_text = f"""
================================================================================
KẾT QUẢ: {MODE.upper()} | {len(X_all):,} MẪU | CỬA SỔ CIR: FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1}
================================================================================
Quy trình: Gộp 3 file → Shuffle → Chia 60/20/20 (stratified)
Kích thước: {len(X_all):,} mẫu  (Train: {len(idx_tr):,} | Val: {len(idx_va):,} | Test: {len(idx_te):,})
Số đặc trưng CIR: {N_CIR} (cửa sổ FP_IDX-{FP_OFFSET_PRE} .. FP_IDX+{FP_OFFSET_POST-1})
Số PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{PCA_N}
Fold delta: {fold_delta:.4f} pp

ĐỘ CHÍNH XÁC TỪNG NHÃN (F32 vs INT8):
{'-' * 80}
"""
    for r in rows[:NUM_CLASSES]:
        summary_text += (
            f"  {r['Label']:<12}: "
            f"F32: {r['F32_Correct']:>10} ({r['F32_Accuracy (%)']:>6.2f}%)  |  "
            f"INT8: {r['INT8_Correct']:>10} ({r['INT8_Accuracy (%)']:>6.2f}%)  |  "
            f"F1-F32: {r['F32_F1 (%)']:>6.2f}%  F1-INT8: {r['INT8_F1 (%)']:>6.2f}%\n"
        )
    summary_text += f"""{'-' * 80}
Overall: F32 {total_corr_f32}/{total_test} ({acc_fold:.2f}%) | INT8 {total_corr_i8}/{total_test} ({acc_i8:.2f}%)

So sánh F32 vs INT8:
  Accuracy:          F32: {acc_fold:.2f}%  INT8: {acc_i8:.2f}%  (Δ {acc_fold - acc_i8:+.2f} pp)
  Macro-F1:          F32: {rep_fold['macro avg']['f1-score']*100:.2f}%  INT8: {rep_i8['macro avg']['f1-score']*100:.2f}%
  Kích thước TFLite: F32: {size_f32_kb:.2f} KB  INT8: {size_i8_kb:.2f} KB  (nén {size_f32_kb/size_i8_kb:.2f}×)
  Latency (CPU):     F32: {lat_f32:.3f} ms  INT8: {lat_i8:.3f} ms

Ma trận nhầm lẫn F32 (Folded):
{cm_fold}

Ma trận nhầm lẫn INT8:
{cm_i8}

Chi tiết từng nhãn:
{df_per_label.to_string(index=False)}
================================================================================
"""
    (OUT_DIR / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    entry = {
        "dataset":        MODE,
        "files":          "LOS_315G2 + BOARD + GLASS_315G2",
        "fp_window":      f"FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1}",
        "n_samples":      len(X_all),
        "n_features":     N_CIR,
        "acc_f32":        round(acc_fold, 2),
        "acc_int8":       round(acc_i8,   2),
        "macro_f1_f32":   round(rep_fold["macro avg"]["f1-score"] * 100, 2),
        "macro_f1_int8":  round(rep_i8["macro avg"]["f1-score"]   * 100, 2),
        "size_f32_kb":    round(size_f32_kb, 2),
        "size_i8_kb":     round(size_i8_kb,  2),
        "lat_f32_ms":     round(lat_f32, 3),
        "lat_int8_ms":    round(lat_i8,  3),
        "n_open_pc":      n_open,
        "fold_delta_pp":  round(fold_delta, 4),
    }
    pd.DataFrame([entry]).to_csv(OUT_DIR / "summary.csv", index=False)

    # Cập nhật overall_comparison.csv chung
    comp_file = RESULT_DIR / "overall_comparison.csv"
    if comp_file.exists():
        df_comp = pd.read_csv(comp_file)
        df_comp = df_comp[df_comp["dataset"] != MODE]
        df_comp = pd.concat([df_comp, pd.DataFrame([entry])], ignore_index=True)
    else:
        df_comp = pd.DataFrame([entry])
    df_comp.to_csv(comp_file, index=False)

    print(f"\nHoàn thành! Kết quả lưu tại: {OUT_DIR}")


if __name__ == "__main__":
    main()
