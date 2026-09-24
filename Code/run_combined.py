"""
run_combined.py
===============
Gộp cả 2 bộ dữ liệu (static315G2.csv và moving315G2.csv):
  - Chỉ dùng 50 đặc trưng CIR (không meta)
  - Shuffle toàn bộ dữ liệu
  - Phân chia 60% Train, 20% Val, 20% Test (stratified)
  - Huấn luyện SPaG-Net multi-class (4 nhãn: LOS, Board, Glass, Wall)
  - Gập mô hình (Folded SPaG-Net)
  - Lượng hóa Full-Integer INT8 PTQ
  - Lưu kết quả vào result/combined/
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
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 456
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 4
CLASS_NAMES = ["0: LOS", "1: Board", "2: Glass", "3: Wall"]
N_CIR = 50
PCA_N = 50
L1_GATE = 1e-2
GATE_OPEN_THR = 0.10
HIDDEN = [64, 64, 32]
DROPOUT = 0.25
BATCH_SIZE = 256
EPOCHS = 200
LR = 1e-3
ES_PAT = 25
CALIB_N = 500


@tf.keras.utils.register_keras_serializable(package="custom")
class PCAGate(tf.keras.layers.Layer):
    def __init__(self, n, l1=0.0, **kw):
        super().__init__(**kw)
        self.n = n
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
    inp = tf.keras.Input(shape=(N_CIR,), name="cir_raw")
    pl = tf.keras.layers.Dense(PCA_N, use_bias=False, name="pca_projection", trainable=False)(inp)
    gated = PCAGate(PCA_N, l1=L1_GATE, name="pca_gate")(pl)
    x = gated
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    m = tf.keras.Model(inp, out, name="SPaG_Net_Combined")
    m.get_layer("pca_projection").set_weights([p_matrix])
    return m


def build_folded_net():
    inp = tf.keras.Input(shape=(N_CIR,), name="cir_raw")
    x = inp
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    return tf.keras.Model(inp, out, name="SPaG_Net_Folded_Combined")


def eval_tflite(tflite_bytes, x_test):
    it = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    ind = it.get_input_details()
    outd = it.get_output_details()
    preds = []
    for x in x_test:
        it.set_tensor(ind[0]["index"], x.reshape(1, -1).astype(ind[0]["dtype"]))
        it.invoke()
        preds.append(int(np.argmax(it.get_tensor(outd[0]["index"]))))
    return np.array(preds)


def measure_latency_ms(tflite_bytes, x_sample, n_iters=300):
    it = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    ind = it.get_input_details()
    xin = x_sample.reshape(1, -1).astype(ind[0]["dtype"])
    for _ in range(50):
        it.set_tensor(ind[0]["index"], xin)
        it.invoke()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        it.set_tensor(ind[0]["index"], xin)
        it.invoke()
    return (time.perf_counter() - t0) / n_iters * 1000


def plot_confusion_matrix(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=True,
        xticklabels=class_names, yticklabels=class_names, ax=ax,
        annot_kws={"size": 11}
    )
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_cir_data(csv_path):
    """
    Đọc dataset và chỉ trích xuất đúng 50 đặc trưng CIR (CIR0 -> CIR49) cùng cột nhãn.
    Bỏ qua các trường metadata (anchor_id, range, FP_IDX, FP_AMP*, STDEV_NOISE, CIR_PWR, MAX_NOISE).
    """
    df = pd.read_csv(csv_path)
    
    # 50 đặc trưng CIR
    cir_cols = [f"CIR{i}" for i in range(N_CIR)]
    if not all(c in df.columns for c in cir_cols):
        # Fallback nếu tên cột dạng f9..f58
        f_cols = [f"f{i}" for i in range(9, 9 + N_CIR)]
        if all(c in df.columns for c in f_cols):
            cir_cols = f_cols
        else:
            # Fallback nếu cột có tiền tố CIR
            cir_candidates = [c for c in df.columns if c.upper().startswith("CIR")]
            if len(cir_candidates) >= N_CIR:
                cir_cols = cir_candidates[:N_CIR]
            else:
                raise KeyError(f"Không tìm đủ {N_CIR} cột CIR trong file {csv_path}")

    # Xác định cột nhãn
    label_col = None
    for cand in ["Label", "label", "actual_range", "target", "y"]:
        if cand in df.columns:
            label_col = cand
            break
    if label_col is None:
        raise KeyError(f"Không tìm thấy cột nhãn trong file {csv_path}")

    X = df[cir_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)
    print(f"Đã đọc {csv_path.name}: {len(X):,} mẫu, {len(cir_cols)} đặc trưng CIR ({cir_cols[0]}..{cir_cols[-1]})")
    return X, y


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Huấn luyện và lượng hóa SPaG-Net với 50 CIR")
    parser.add_argument("--mode", type=str, default="combined",
                        choices=["combined", "static", "moving", "moving_to_static", "static_to_moving"],
                        help="Chế độ dữ liệu: combined (mặc định), static, moving, moving_to_static, hoặc static_to_moving")
    args = parser.parse_args()

    mode = args.mode
    out_dir = RESULT_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"BẮT ĐẦU XỬ LÝ DỮ LIỆU - CHẾ ĐỘ: {mode.upper()} (CHỈ DÙNG 50 ĐẶC TRƯNG CIR)")
    print("=" * 80)

    # Đọc dữ liệu Static và Moving
    static_file = DATA_DIR / "static315G2.csv"
    moving_file = DATA_DIR / "moving315G2.csv"

    if mode == "moving_to_static":
        print("\n[CHẾ ĐỘ CROSS-DOMAIN]: Huấn luyện trên MOVING (40,000 mẫu) -> Đánh giá trên STATIC (4,000 mẫu)")
        X_m, y_m = load_cir_data(moving_file)
        X_s, y_s = load_cir_data(static_file)

        # Shuffle Moving trước khi chia train/val
        rng = np.random.RandomState(SEED)
        perm_m = rng.permutation(len(y_m))
        X_m, y_m = X_m[perm_m], y_m[perm_m]

        # Chia Moving thành 80% Train, 20% Val
        idx_tr, idx_va = train_test_split(np.arange(len(y_m)), test_size=0.20, random_state=SEED, stratify=y_m)
        X_all = X_m
        y_all = y_m

        # Chuẩn hóa
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_m[idx_tr]).astype(np.float32)
        X_va = scaler.transform(X_m[idx_va]).astype(np.float32)
        X_te = scaler.transform(X_s).astype(np.float32)
        y_tr, y_va, y_te = y_m[idx_tr], y_m[idx_va], y_s
        idx_te = np.arange(len(y_te))

        print(f"\nPhân chia Cross-domain:")
        print(f"  - Train (Moving): {len(X_tr):,} mẫu (80% Moving)")
        print(f"  - Val   (Moving): {len(X_va):,} mẫu (20% Moving)")
        print(f"  - Test  (Static): {len(X_te):,} mẫu (100% Static)")

    elif mode == "static_to_moving":
        print("\n[CHẾ ĐỘ CROSS-DOMAIN]: Huấn luyện trên STATIC (4,000 mẫu) -> Đánh giá trên MOVING (40,000 mẫu)")
        X_s, y_s = load_cir_data(static_file)
        X_m, y_m = load_cir_data(moving_file)

        # Shuffle Static
        rng = np.random.RandomState(SEED)
        perm_s = rng.permutation(len(y_s))
        X_s, y_s = X_s[perm_s], y_s[perm_s]

        idx_tr, idx_va = train_test_split(np.arange(len(y_s)), test_size=0.20, random_state=SEED, stratify=y_s)
        X_all = X_s
        y_all = y_s

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_s[idx_tr]).astype(np.float32)
        X_va = scaler.transform(X_s[idx_va]).astype(np.float32)
        X_te = scaler.transform(X_m).astype(np.float32)
        y_tr, y_va, y_te = y_s[idx_tr], y_s[idx_va], y_m
        idx_te = np.arange(len(y_te))

        print(f"\nPhân chia Cross-domain:")
        print(f"  - Train (Static): {len(X_tr):,} mẫu (80% Static)")
        print(f"  - Val   (Static): {len(X_va):,} mẫu (20% Static)")
        print(f"  - Test  (Moving): {len(X_te):,} mẫu (100% Moving)")

    else:
        if mode == "static":
            X_all, y_all = load_cir_data(static_file)
        elif mode == "moving":
            X_all, y_all = load_cir_data(moving_file)
        else:  # combined
            X_s, y_s = load_cir_data(static_file)
            X_m, y_m = load_cir_data(moving_file)
            X_all = np.concatenate([X_s, X_m], axis=0)
            y_all = np.concatenate([y_s, y_m], axis=0)
            print(f"\n[BƯỚC 1: MIX] Đã gộp (mix) 2 bộ dữ liệu: {len(X_all):,} mẫu (Static: {len(X_s):,} + Moving: {len(X_m):,})")

        # Xáo trộn (Shuffle) toàn bộ dữ liệu trước khi chia train/val/test
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(len(y_all))
        X_all = X_all[perm]
        y_all = y_all[perm]
        print(f"[BƯỚC 2: SHUFFLE] Đã xáo trộn ngẫu nhiên (shuffle) toàn bộ {len(X_all):,} mẫu (seed = {SEED})")

        for c in range(NUM_CLASSES):
            print(f"  - Phân bố nhãn {CLASS_NAMES[c]}: {(y_all == c).sum():,} mẫu")

        # Phân chia dữ liệu sau khi mix và shuffle: 60% Train, 20% Val, 20% Test (Stratified)
        idx_all = np.arange(len(y_all))
        idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.40, random_state=SEED, stratify=y_all)
        idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=y_all[idx_tmp])

        print(f"\n[BƯỚC 3: SPLIT] Phân chia sau khi Shuffle: 60% Train, 20% Val, 20% Test (Stratified)")
        print(f"  - Train: {len(idx_tr):,} mẫu (60%)")
        print(f"  - Val:   {len(idx_va):,} mẫu (20%)")
        print(f"  - Test:  {len(idx_te):,} mẫu (20%)")

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_all[idx_tr]).astype(np.float32)
        X_va = scaler.transform(X_all[idx_va]).astype(np.float32)
        X_te = scaler.transform(X_all[idx_te]).astype(np.float32)
        y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]

    # 7. Học ma trận PCA 50 components trên tập Train
    pca = PCA(n_components=PCA_N, random_state=SEED)
    pca.fit(X_tr)
    P_matrix = pca.components_.T.astype(np.float32)

    # 8. Huấn luyện mô hình SPaG-Net
    tf.keras.backend.clear_session()
    model = build_spag_net(P_matrix)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    cbs = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=ES_PAT, min_delta=1e-5, restore_best_weights=True, verbose=1
        )
    ]

    print(f"\nHuấn luyện SPaG-Net trên tập Gộp (Batch: {BATCH_SIZE}, Epochs: {EPOCHS})...")
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        verbose=1
    )

    preds_spag_f32 = np.argmax(model.predict(X_te, verbose=0), axis=1)
    acc_spag_f32 = accuracy_score(y_te, preds_spag_f32) * 100
    print(f"\nSPaG-Net F32 Accuracy trên tập Test gộp: {acc_spag_f32:.2f}%")

    g_signed = model.get_layer("pca_gate").get_weights()[0].astype(np.float32)
    g_abs = np.abs(g_signed)
    n_open = int((g_abs / (g_abs.max() + 1e-12) > GATE_OPEN_THR).sum())
    print(f"Số lượng PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{PCA_N}")

    # 9. Gập mô hình (Folded SPaG-Net)
    folded = build_folded_net()
    for i in range(1, len(HIDDEN) + 1):
        folded.get_layer(f"bn_{i}").set_weights(model.get_layer(f"bn_{i}").get_weights())
        if i >= 2:
            folded.get_layer(f"dense_{i}").set_weights(model.get_layer(f"dense_{i}").get_weights())
    folded.get_layer("output").set_weights(model.get_layer("output").get_weights())

    W1, b1 = model.get_layer("dense_1").get_weights()
    Pw = model.get_layer("pca_projection").get_weights()[0]
    W1_folded = (Pw @ (g_signed[:, None] * W1)).astype(np.float32)
    folded.get_layer("dense_1").set_weights([W1_folded, b1])

    preds_fold_f32 = np.argmax(folded.predict(X_te, verbose=0), axis=1)
    acc_fold_f32 = accuracy_score(y_te, preds_fold_f32) * 100
    fold_delta = abs(acc_fold_f32 - acc_spag_f32)
    print(f"Folded F32 Accuracy: {acc_fold_f32:.2f}% | Fold delta: {fold_delta:.4f} pp")

    # 10. Chuyển đổi TFLite F32 và INT8 PTQ
    conv_f32 = tf.lite.TFLiteConverter.from_keras_model(folded)
    conv_f32.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tfl_f32 = conv_f32.convert()
    path_f32 = out_dir / f"spagnet_folded_{mode}_float32.tflite"
    path_f32.write_bytes(tfl_f32)

    calib_idx = np.random.RandomState(SEED).choice(len(X_tr), size=min(CALIB_N, len(X_tr)), replace=False)
    X_calib = X_tr[calib_idx].astype(np.float32)

    def rep_ds():
        for i in range(len(X_calib)):
            yield [X_calib[i:i+1]]

    conv_i8 = tf.lite.TFLiteConverter.from_keras_model(folded)
    conv_i8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_i8.representative_dataset = rep_ds
    conv_i8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_i8.inference_input_type = tf.float32
    conv_i8.inference_output_type = tf.float32
    tfl_i8 = conv_i8.convert()
    path_i8 = out_dir / f"spagnet_folded_{mode}_int8.tflite"
    path_i8.write_bytes(tfl_i8)

    size_f32_kb = len(tfl_f32) / 1024.0
    size_i8_kb = len(tfl_i8) / 1024.0

    print(f"Đang đánh giá mô hình INT8 trên toàn bộ {len(X_te):,} mẫu test...")
    preds_i8 = eval_tflite(tfl_i8, X_te)
    acc_i8 = accuracy_score(y_te, preds_i8) * 100
    print(f"INT8 Test Accuracy: {acc_i8:.2f}%")

    lat_f32 = measure_latency_ms(tfl_f32, X_te[0])
    lat_i8 = measure_latency_ms(tfl_i8, X_te[0])

    # 11. Đánh giá chi tiết từng Label & Ma trận nhầm lẫn
    cm_f32 = confusion_matrix(y_te, preds_fold_f32)
    cm_i8 = confusion_matrix(y_te, preds_i8)

    rep_f32 = classification_report(y_te, preds_fold_f32, target_names=CLASS_NAMES, digits=4, output_dict=True)
    rep_i8 = classification_report(y_te, preds_i8, target_names=CLASS_NAMES, digits=4, output_dict=True)

    rows = []
    total_test = len(y_te)
    total_corr_f32 = int((preds_fold_f32 == y_te).sum())
    total_corr_i8 = int((preds_i8 == y_te).sum())

    for c_idx, c_name in enumerate(CLASS_NAMES):
        support = int(rep_f32[c_name]["support"])
        corr_f32 = int(cm_f32[c_idx, c_idx])
        corr_i8 = int(cm_i8[c_idx, c_idx])
        acc_c_f32 = round(corr_f32 / support * 100, 2)
        acc_c_i8 = round(corr_i8 / support * 100, 2)

        rows.append({
            "Label": c_name,
            "Support": support,
            "F32_Correct": f"{corr_f32}/{support}",
            "F32_Accuracy (%)": acc_c_f32,
            "INT8_Correct": f"{corr_i8}/{support}",
            "INT8_Accuracy (%)": acc_c_i8,
            "F32_Precision (%)": round(rep_f32[c_name]["precision"] * 100, 2),
            "F32_Recall (%)": round(rep_f32[c_name]["recall"] * 100, 2),
            "F32_F1 (%)": round(rep_f32[c_name]["f1-score"] * 100, 2),
            "INT8_Precision (%)": round(rep_i8[c_name]["precision"] * 100, 2),
            "INT8_Recall (%)": round(rep_i8[c_name]["recall"] * 100, 2),
            "INT8_F1 (%)": round(rep_i8[c_name]["f1-score"] * 100, 2),
        })

    rows.append({
        "Label": "Overall (Total)",
        "Support": total_test,
        "F32_Correct": f"{total_corr_f32}/{total_test}",
        "F32_Accuracy (%)": round(acc_fold_f32, 2),
        "INT8_Correct": f"{total_corr_i8}/{total_test}",
        "INT8_Accuracy (%)": round(acc_i8, 2),
        "F32_Precision (%)": round(rep_f32["weighted avg"]["precision"] * 100, 2),
        "F32_Recall (%)": round(rep_f32["weighted avg"]["recall"] * 100, 2),
        "F32_F1 (%)": round(rep_f32["weighted avg"]["f1-score"] * 100, 2),
        "INT8_Precision (%)": round(rep_i8["weighted avg"]["precision"] * 100, 2),
        "INT8_Recall (%)": round(rep_i8["weighted avg"]["recall"] * 100, 2),
        "INT8_F1 (%)": round(rep_i8["weighted avg"]["f1-score"] * 100, 2),
    })

    rows.append({
        "Label": "Macro Avg",
        "Support": total_test,
        "F32_Correct": "-",
        "F32_Accuracy (%)": round(np.mean([r["F32_Accuracy (%)"] for r in rows[:NUM_CLASSES]]), 2),
        "INT8_Correct": "-",
        "INT8_Accuracy (%)": round(np.mean([r["INT8_Accuracy (%)"] for r in rows[:NUM_CLASSES]]), 2),
        "F32_Precision (%)": round(rep_f32["macro avg"]["precision"] * 100, 2),
        "F32_Recall (%)": round(rep_f32["macro avg"]["recall"] * 100, 2),
        "F32_F1 (%)": round(rep_f32["macro avg"]["f1-score"] * 100, 2),
        "INT8_Precision (%)": round(rep_i8["macro avg"]["precision"] * 100, 2),
        "INT8_Recall (%)": round(rep_i8["macro avg"]["recall"] * 100, 2),
        "INT8_F1 (%)": round(rep_i8["macro avg"]["f1-score"] * 100, 2),
    })

    df_per_label = pd.DataFrame(rows)
    df_per_label.to_csv(out_dir / "per_label_metrics.csv", index=False)

    plot_confusion_matrix(cm_f32, CLASS_NAMES, f"Confusion Matrix (F32) - {mode.capitalize()} Dataset", out_dir / f"cm_{mode}_f32.png")
    plot_confusion_matrix(cm_i8, CLASS_NAMES, f"Confusion Matrix (INT8) - {mode.capitalize()} Dataset", out_dir / f"cm_{mode}_int8.png")

    summary_text = f"""
================================================================================
KẾT QUẢ THỰC NGHIỆM TẬP DỮ LIỆU {mode.upper()}: {len(X_all):,} MẪU
================================================================================
Quy trình: Mix 2 file -> Shuffle toàn bộ -> Phân chia Train 60%, Val 20%, Test 20%
Kích thước: {len(X_all):,} dòng (Train: {len(idx_tr):,}, Val: {len(idx_va):,}, Test: {len(idx_te):,})
Số đặc trưng CIR: {N_CIR} (chỉ dùng CIR0 -> CIR49)
Số PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{PCA_N}
Fold delta (|Folded F32 - SPaG-Net F32|): {fold_delta:.4f} pp

ĐỘ CHÍNH XÁC TỪNG LABEL (F32 vs INT8):
{'-' * 80}
"""
    for r in rows[:NUM_CLASSES]:
        summary_text += (
            f"Nhãn {r['Label']:<12}: "
            f"F32: {r['F32_Correct']} ({r['F32_Accuracy (%)']}%) | "
            f"INT8: {r['INT8_Correct']} ({r['INT8_Accuracy (%)']}%) | "
            f"F1 F32: {r['F32_F1 (%)']}% | F1 INT8: {r['INT8_F1 (%)']}%\n"
        )
    summary_text += f"""{'-' * 80}
Tổng thể (Overall):  F32: {total_corr_f32}/{total_test} ({acc_fold_f32:.2f}%) | INT8: {total_corr_i8}/{total_test} ({acc_i8:.2f}%)

So sánh F32 vs INT8:
- Accuracy:         F32: {acc_fold_f32:.2f}% | INT8: {acc_i8:.2f}% (Độ lệch: {acc_fold_f32 - acc_i8:+.2f} pp)
- Macro-F1:         F32: {rep_f32['macro avg']['f1-score']*100:.2f}% | INT8: {rep_i8['macro avg']['f1-score']*100:.2f}%
- Kích thước TFLite: F32: {size_f32_kb:.2f} KB | INT8: {size_i8_kb:.2f} KB (Nén: {size_f32_kb/size_i8_kb:.2f}x)
- Latency (PC proxy): F32: {lat_f32:.3f} ms | INT8: {lat_i8:.3f} ms

Ma trận nhầm lẫn F32:
{cm_f32}

Ma trận nhầm lẫn INT8:
{cm_i8}

Bảng chỉ số chi tiết từng Label:
{df_per_label.to_string(index=False)}
================================================================================
"""
    (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    entry = {
        "dataset": f"{mode} ({'static+moving' if mode == 'combined' else mode})",
        "mode": mode,
        "n_samples": len(X_all),
        "n_features": N_CIR,
        "acc_f32": round(acc_fold_f32, 2),
        "acc_int8": round(acc_i8, 2),
        "macro_f1_f32": round(rep_f32["macro avg"]["f1-score"] * 100, 2),
        "macro_f1_int8": round(rep_i8["macro avg"]["f1-score"] * 100, 2),
        "size_f32_kb": round(size_f32_kb, 2),
        "size_i8_kb": round(size_i8_kb, 2),
        "lat_f32_ms": round(lat_f32, 3),
        "lat_int8_ms": round(lat_i8, 3),
        "n_open_pc": n_open,
        "fold_delta_pp": round(fold_delta, 4),
    }
    pd.DataFrame([entry]).to_csv(out_dir / "summary.csv", index=False)

    # Cập nhật overall_comparison.csv
    comp_file = RESULT_DIR / "overall_comparison.csv"
    if comp_file.exists():
        df_comp = pd.read_csv(comp_file)
        # Bỏ row cùng mode cũ nếu có
        df_comp = df_comp[df_comp["mode"] != mode]
        df_comp = pd.concat([df_comp, pd.DataFrame([entry])], ignore_index=True)
    else:
        df_comp = pd.DataFrame([entry])
    df_comp.to_csv(comp_file, index=False)

    print(f"Hoàn thành quá trình chạy cho chế độ {mode}!")


if __name__ == "__main__":
    main()
