"""
compare_models.py
=================
So sánh hiệu năng giữa 4 mô hình:
  1. MLP
  2. CNN (1D-CNN)
  3. LSTM
  4. SPaG-Net (SPaG-Net với PCA Gate + Folded)

Tất cả mô hình được huấn luyện và đánh giá trên cùng tập dữ liệu:
  - Bộ dữ liệu ĐỘNG trong Data/: LOS_315G2, BOARD_315G2, GLASS_315G2, NLOS_315G2
    (40.000 mẫu tổng cộng) — các file đo tĩnh (*Static*) không dùng để huấn luyện
  - Đặc trưng: cửa sổ CIR quanh First Path 50 mẫu (FP - 2 .. FP + 47), ghép thêm
    các đặc trưng kênh trong PHY_COLS khi USE_PHY=True
  - Chia tập theo SPLIT_MODE (mặc định "block"):
      "block"  = mỗi file cắt thành các khối LIÊN TỤC theo thời gian, rồi xáo
                 trộn thứ tự bên trong từng tập
      "random" = shuffle toàn bộ rồi chia stratified (cách cũ)
  - TEST_SOURCE="static": train+val trên toàn bộ dữ liệu động, test trên gộp
    4 file ĐO TĨNH (cross-condition) — không chia sẻ phiên đo với tập huấn luyện
  - Chuẩn hoá StandardScaler fit trên tập Train; PCA của SPaG-Net chỉ fit trên
    50 cột CIR của tập Train

Độ chính xác được tính cho từng nhãn (LOS, Board, Glass, Wall) của từng mô hình.
"""

import os
import re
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
    confusion_matrix, accuracy_score, precision_recall_fscore_support, classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 456
# Keras 3 (TF 2.22) lấy trọng số khởi tạo từ module ``random`` của PYTHON khi
# ``seed=None`` — ``tf.random.set_seed`` KHÔNG đụng tới nó. Vì vậy bản cũ chỉ seed
# ``random`` một lần lúc import: model ĐẦU TIÊN tất định, các model sau trôi theo
# dòng ``random`` đã tiêu thụ. Đo được: 5 lần chạy cùng dữ liệu, cùng seed cho
# 82,49%…89,50% (SD 2,81 điểm). ``set_random_seed`` đặt seed cho cả
# random/numpy/tensorflow và phải gọi lại TRƯỚC MỖI lần dựng model.
tf.keras.utils.set_random_seed(SEED)

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "../Data"
RESULT_DIR = BASE_DIR / "../result"

# ── Cấu hình chia tập ─────────────────────────────────────────────────────────
# "block"  = chia khối liên tục theo từng phiên đo (không rò rỉ theo thời gian)
# "random" = shuffle toàn bộ rồi chia stratified (cách cũ)
SPLIT_MODE   = "block"   # "block" = chia khối liên tục | "random" = shuffle rồi chia stratified
SPLIT_RATIOS = (0.6, 0.2, 0.2)   # Train / Val / Test

# ── Tập test ──────────────────────────────────────────────────────────────────
# "dynamic" = giữ 20% cuối mỗi phiên động làm test (mặc định)
# "static"  = train+val trên TOÀN BỘ dữ liệu động, test trên gộp 4 file đo tĩnh
TEST_SOURCE  = "dynamic"
SPLIT_RATIOS_STATIC_TEST = (0.9, 0.1)

# ── Đặc trưng & nạp dữ liệu: do split_io.py sở hữu ────────────────────────────
# Việc đọc CSV và chia tập đã chuyển hẳn sang ``split_io.py`` (nguồn sự thật duy
# nhất), và phép chia được ĐÓNG BĂNG thành ``Data/splits/*.npz``. Script này chỉ
# còn ĐỌC lại, không tự chia. Chưa có npz thì chạy: python3 Code/make_split.py
from split_io import (
    SPLIT_DIR,
    LABEL_NAMES, STATIC_PATTERN,
    N_CIR, FP_OFFSET_PRE, FP_OFFSET_POST, MAX_CIR_IDX,
    PHY_COLS, N_PHY, USE_PHY, N_IN, PHY_TAG,
    NUM_CLASSES, CLASS_NAMES, DATA_FILES, SKIPPED_STATIC,
    split_path, load_split,
)
if TEST_SOURCE == "static":
    MODE = f"statictest{PHY_TAG}"
else:
    MODE = f"{SPLIT_MODE}{PHY_TAG}"

OUT_DIR    = RESULT_DIR / f"model_comparison_{MODE}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Màu cho biểu đồ độ chính xác từng nhãn (theo thứ tự nhãn 0, 1, 2, 3)
CLASS_COLORS = ["#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]


BATCH_SIZE   = 256
EPOCHS       = 150
LR           = 1e-3
ES_PAT       = 15
DROPOUT      = 0.40
L2_REG       = 3e-3

# Trọng số lớp khi huấn luyện — áp dụng CHO CẢ 4 MÔ HÌNH để so sánh công bằng.
# Lớp 3 (Wall) là lớp khó nhất: nó là lớp DUY NHẤT mà các phiên đo khác nhau rõ về
# cự ly, và trong mọi phép chia nó luôn có recall thấp nhất (≈58–72% so với
# 91–99% của ba lớp kia). Nâng lên 1,5 đẩy mô hình chú ý hơn vào nó, đổi lại có
# thể mất chút độ chính xác ở ba lớp dễ. Keras hiểu dict {chỉ_số_lớp: trọng_số};
# lớp không có mặt mặc định là 1,0.
CLASS_WEIGHT = None

# ══════════════════════════════════════════════════════════════════════════════
# Kiến trúc 4 Mô Hình
# ══════════════════════════════════════════════════════════════════════════════

# 1. MLP
def build_mlp(input_dim=N_IN, num_classes=NUM_CLASSES):
    inp = tf.keras.Input(shape=(input_dim,), name="mlp_input")
    x = inp
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    for i, u in enumerate([64, 64, 32], 1):
        x = tf.keras.layers.Dense(u, kernel_regularizer=reg, name=f"mlp_dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"mlp_bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"mlp_relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"mlp_drop_{i}")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="mlp_output")(x)
    return tf.keras.Model(inp, out, name="MLP")

# 2. CNN (1D-CNN)
def build_cnn(input_dim=N_IN, num_classes=NUM_CLASSES):
    inp = tf.keras.Input(shape=(input_dim, 1), name="cnn_input")
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    x = tf.keras.layers.Conv1D(filters=32, kernel_size=5, padding="same", kernel_regularizer=reg, name="conv1")(inp)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)
    
    x = tf.keras.layers.Conv1D(filters=64, kernel_size=3, padding="same", kernel_regularizer=reg, name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)
    
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(64, kernel_regularizer=reg, name="dense1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="drop1")(x)
    x = tf.keras.layers.Dense(32, kernel_regularizer=reg, name="dense2")(x)
    x = tf.keras.layers.ReLU(name="relu4")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="drop2")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="cnn_output")(x)
    return tf.keras.Model(inp, out, name="CNN")

# 3. LSTM
def build_lstm(input_dim=N_IN, num_classes=NUM_CLASSES):
    inp = tf.keras.Input(shape=(input_dim, 1), name="lstm_input")
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    x = tf.keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(inp)
    x = tf.keras.layers.Dropout(DROPOUT, name="lstm_drop_1")(x)
    x = tf.keras.layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
    x = tf.keras.layers.Dropout(DROPOUT, name="lstm_drop_2")(x)
    x = tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=reg, name="lstm_dense")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="lstm_output")(x)
    return tf.keras.Model(inp, out, name="LSTM")

# 4. SPaG-Net
@tf.keras.utils.register_keras_serializable(package="custom")
class PCAGate(tf.keras.layers.Layer):
    """Cổng học được trên các thành phần PCA.

    Chỉ ``n_trainable`` vị trí đầu (50 thành phần CIR) là tham số huấn luyện;
    các vị trí còn lại (đặc trưng kênh) đi thẳng qua với hệ số 1.
    """

    def __init__(self, n, n_trainable=None, l1=0.0, **kw):
        super().__init__(**kw)
        self.n  = n
        self.n_trainable = n if n_trainable is None else n_trainable
        self.l1 = l1

    def build(self, _):
        self.g = self.add_weight(
            shape=(self.n_trainable,), initializer="ones", trainable=True, name="gate"
        )

    def gate_full(self):
        """Vector cổng đầy đủ ``n`` chiều — dùng chung cho ``call`` và bước fold."""
        if self.n_trainable == self.n:
            return self.g
        return tf.concat([self.g, tf.ones([self.n - self.n_trainable])], axis=0)

    def call(self, x, training=None):
        if training and self.l1 > 0:
            self.add_loss(self.l1 * tf.reduce_sum(tf.abs(self.g)))
        return x * self.gate_full()

    def get_config(self):
        c = super().get_config()
        c.update({"n": self.n, "n_trainable": self.n_trainable, "l1": self.l1})
        return c

def build_spag_net(p_matrix, input_dim=N_IN, num_classes=NUM_CLASSES):
    """SPaG-Net trên đầu vào ``input_dim`` chiều (50 CIR [+ 7 vật lý]).

    ``p_matrix`` là (N_CIR, N_CIR). Tầng chiếu dùng **ma trận khối**
    ``blockdiag(Pw, I₇)``: trọng số 57×57 nên ``W @ [cir ; phy] = [Pw @ cir ; phy]``
    — toán học tương đương phép cắt tensor, nhưng chỉ là một tầng Dense thường
    nên an toàn khi lượng hóa INT8.
    """
    n_cir = p_matrix.shape[0]
    inp = tf.keras.Input(shape=(input_dim,), name="cir_raw")

    W = np.zeros((input_dim, input_dim), dtype=np.float32)
    W[:n_cir, :n_cir] = p_matrix            # khối PCA cho các mẫu CIR
    if input_dim > n_cir:
        W[n_cir:, n_cir:] = np.eye(input_dim - n_cir)   # đặc trưng vật lý đi thẳng

    pl    = tf.keras.layers.Dense(input_dim, use_bias=False, name="pca_projection", trainable=False)(inp)
    gated = PCAGate(input_dim, n_trainable=n_cir, l1=1e-2, name="pca_gate")(pl)
    x = gated
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    for i, u in enumerate([64, 64, 32], 1):
        x = tf.keras.layers.Dense(u, kernel_regularizer=reg, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="output")(x)
    m   = tf.keras.Model(inp, out, name="SPaG_Net")
    m.get_layer("pca_projection").set_weights([W])
    return m

# ══════════════════════════════════════════════════════════════════════════════
# Đo độ trễ suy luận (ms / sample)
# ══════════════════════════════════════════════════════════════════════════════
def measure_latency_keras(model, sample_input, n_iters=300):
    # Warmup
    for _ in range(30):
        _ = model(sample_input, training=False)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model(sample_input, training=False)
    return (time.perf_counter() - t0) / n_iters * 1000

# ══════════════════════════════════════════════════════════════════════════════
# Tiện ích biểu đồ
# ══════════════════════════════════════════════════════════════════════════════
def bar_ylim(series_list, pad=3.0):
    """Giới hạn trục Y cho biểu đồ cột: vừa đủ chứa dữ liệu và nhãn số trên đỉnh.

    Tính động theo dữ liệu thay vì cố định 80..100, tránh cột bị cắt mất khi
    thêm nhãn khó (Wall) làm độ chính xác tụt xuống dưới ngưỡng cũ.
    """
    lo = min(float(np.min(np.asarray(s, dtype=float))) for s in series_list)
    return max(0.0, np.floor(lo) - pad - 2), 100.0 + pad


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    file_names = " + ".join(n for _, _, n in DATA_FILES)
    feat_desc  = (f"{N_CIR} mẫu CIR + {N_PHY} đặc trưng vật lý = {N_IN} chiều"
                  if USE_PHY else f"{N_CIR} mẫu CIR (50 chiều)")
    print("=" * 80)
    print(f"SO SÁNH 4 MÔ HÌNH: CNN, MLP, SPaG-Net, LSTM TRÊN TẬP DỮ LIỆU CIR")
    print(f"Đặc trưng: {feat_desc}")
    print(f"{NUM_CLASSES} FILE ĐỘNG: {file_names}")
    if USE_PHY:
        print(f"{N_PHY} đặc trưng kênh: {', '.join(PHY_COLS)}")
    print(f"TRỌNG SỐ LỚP: {CLASS_WEIGHT if CLASS_WEIGHT else 'không dùng (đều = 1,0)'}")
    print("=" * 80)

    # 1. Đọc phép chia ĐÃ ĐÓNG BĂNG từ Data/splits/*.npz
    if SKIPPED_STATIC and TEST_SOURCE != "static":
        print(f"(Bỏ qua {len(SKIPPED_STATIC)} file đo tĩnh: {', '.join(SKIPPED_STATIC)})")
    spath = split_path(SPLIT_MODE, TEST_SOURCE)
    payload = load_split(spath, SPLIT_MODE, TEST_SOURCE)
    X_tr_raw, y_tr = payload["X_tr"], payload["y_tr"]
    X_va_raw, y_va = payload["X_va"], payload["y_va"]
    X_te_raw, y_te = payload["X_te"], payload["y_te"]
    assert X_tr_raw.shape[1] == N_IN, \
        f"Kỳ vọng {N_IN} đặc trưng, npz đang có {X_tr_raw.shape[1]}"

    # Gộp dữ liệu ĐỘNG chỉ để in thống kê mô tả — KHÔNG dùng để chia tập
    _x = [X_tr_raw, X_va_raw] + ([X_te_raw] if TEST_SOURCE == "dynamic" else [])
    _y = [y_tr, y_va] + ([y_te] if TEST_SOURCE == "dynamic" else [])
    X_all, y_all = np.concatenate(_x, axis=0), np.concatenate(_y, axis=0)
    print(f"Tổng số mẫu động: {len(X_all):,} | {X_all.shape[1]} đặc trưng")
    for c, cname in enumerate(CLASS_NAMES):
        print(f"  Nhãn {cname}: {(y_all == c).sum():,} mẫu")

    # 2. Chuẩn hoá (chỉ fit trên tập Train ĐỘNG)
    print("\n[CHUẨN HOÁ] StandardScaler chỉ fit trên tập Train")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_va = scaler.transform(X_va_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    # Định dạng 3D (N, N_IN, 1) cho CNN và LSTM
    X_tr_3d = np.expand_dims(X_tr, axis=-1)
    X_va_3d = np.expand_dims(X_va, axis=-1)
    X_te_3d = np.expand_dims(X_te, axis=-1)

    # 5. Fit PCA cho SPaG-Net — CHỈ trên N_CIR cột CIR của tập Train
    print(f"\n[PCA] Học {N_CIR} components trên {N_CIR} mẫu CIR của tập Train...")
    pca = PCA(n_components=N_CIR, random_state=SEED)
    pca.fit(X_tr[:, :N_CIR])
    P_matrix = pca.components_.T.astype(np.float32)
    print(f"  Phương sai tích lũy: {pca.explained_variance_ratio_.sum()*100:.2f}%")

    # Danh sách các mô hình
    models_config = [
        {
            "name": "CNN",
            "builder": lambda: build_cnn(),
            "X_tr": X_tr_3d, "X_va": X_va_3d, "X_te": X_te_3d,
            "sample_input": X_te_3d[:1]
        },
        {
            "name": "MLP",
            "builder": lambda: build_mlp(),
            "X_tr": X_tr, "X_va": X_va, "X_te": X_te,
            "sample_input": X_te[:1]
        },
        {
            "name": "SPaG",
            "builder": lambda: build_spag_net(P_matrix),
            "X_tr": X_tr, "X_va": X_va, "X_te": X_te,
            "sample_input": X_te[:1]
        },
        {
            "name": "LSTM",
            "builder": lambda: build_lstm(),
            "X_tr": X_tr_3d, "X_va": X_va_3d, "X_te": X_te_3d,
            "sample_input": X_te_3d[:1]
        },
    ]

    results = []
    cms = {}

    for cfg in models_config:
        mname = cfg["name"]
        print("\n" + "=" * 60)
        print(f"▶ BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH: {mname}")
        print("=" * 60)

        tf.keras.backend.clear_session()
        # Phải seed LẠI trước mỗi model: xem ghi chú ở đầu file. Thiếu dòng này thì
        # chỉ model đầu tiên (MLP) tất định, ba model sau trôi theo dòng ``random``.
        tf.keras.utils.set_random_seed(SEED)

        model = cfg["builder"]()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        n_params = model.count_params()
        print(f"Kiến trúc {mname}: {n_params:,} tham số")

        es = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
            restore_best_weights=True, verbose=1
        )

        t_start = time.perf_counter()
        history = model.fit(
            cfg["X_tr"], y_tr,
            validation_data=(cfg["X_va"], y_va),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[es],
            verbose=1,
            class_weight=CLASS_WEIGHT
        )
        train_time = time.perf_counter() - t_start
        stopped_epoch = len(history.history["loss"])

        # Dự đoán trên Test set
        probs = model.predict(cfg["X_te"], batch_size=BATCH_SIZE, verbose=0)
        preds = np.argmax(probs, axis=1)

        acc = accuracy_score(y_te, preds) * 100
        prec, rec, f1, _ = precision_recall_fscore_support(y_te, preds, average="macro")
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_te, preds, average="weighted")
        
        cm = confusion_matrix(y_te, preds)
        cms[mname] = cm

        # Độ chính xác từng class
        class_accs = {}
        for c_idx, c_name in enumerate(CLASS_NAMES):
            total_c = np.sum(y_te == c_idx)
            corr_c  = cm[c_idx, c_idx]
            class_accs[c_name] = (corr_c / total_c) * 100 if total_c else 0.0

        # Đo độ trễ
        lat = measure_latency_keras(model, cfg["sample_input"])

        print(f"→ Kết quả {mname}:")
        print(f"   Accuracy:        {acc:.2f}%")
        print(f"   Macro F1-score:  {f1*100:.2f}%")
        for c_name, c_acc in class_accs.items():
            print(f"   {c_name + ' Acc:':<17}{c_acc:.2f}%")
        print(f"   Latency:         {lat:.3f} ms / sample")
        print(f"   Train time:      {train_time:.1f} s ({stopped_epoch} epochs)")

        row = {
            "Model":           mname,
            "Accuracy (%)":    round(acc, 2),
            "Macro F1 (%)":    round(f1 * 100, 2),
            "Weighted F1 (%)": round(f1_w * 100, 2),
        }
        # Một cột độ chính xác cho mỗi nhãn
        for c_name, c_acc in class_accs.items():
            row[f"{c_name} Acc (%)"] = round(c_acc, 2)
        row.update({
            "Params":         n_params,
            "Latency (ms)":   round(lat, 3),
            "Train Time (s)": round(train_time, 1),
            "Epochs":         stopped_epoch,
        })
        results.append(row)

    # Tạo DataFrame so sánh
    df_res = pd.DataFrame(results)
    use_static = (TEST_SOURCE == "static")
    # Cột mô tả thực nghiệm — để các lần chạy khác cấu hình không lẫn vào nhau
    df_res.insert(0, "Split",      "static-test" if use_static else SPLIT_MODE)
    df_res.insert(1, "Test source", "static (đo tĩnh)" if use_static else "dynamic (đo động)")
    df_res.insert(2, "N features", X_all.shape[1])
    csv_path = OUT_DIR / "comparison_results.csv"
    df_res.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP SO SÁNH 4 MÔ HÌNH")
    print("=" * 80)
    print(df_res.to_string(index=False))
    print("=" * 80)

    # ── Vẽ biểu đồ so sánh ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Biểu đồ 1: Overall Accuracy & Macro F1
    x = np.arange(len(df_res))
    width = 0.35
    axes[0].bar(x - width/2, df_res["Accuracy (%)"], width, label="Accuracy (%)", color="#1f77b4")
    axes[0].bar(x + width/2, df_res["Macro F1 (%)"], width, label="Macro F1 (%)", color="#ff7f0e")
    axes[0].set_ylabel("Tỉ lệ (%)", fontsize=11)
    axes[0].set_title("Độ chính xác và Macro F1 giữa các mô hình", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_res["Model"], fontsize=11)
    axes[0].set_ylim(*bar_ylim([df_res["Accuracy (%)"], df_res["Macro F1 (%)"]]))
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)
    for i in range(len(df_res)):
        axes[0].text(x[i] - width/2, df_res["Accuracy (%)"].iloc[i] + 0.3, f"{df_res['Accuracy (%)'].iloc[i]:.2f}%", ha='center', fontsize=9)
        axes[0].text(x[i] + width/2, df_res["Macro F1 (%)"].iloc[i] + 0.3, f"{df_res['Macro F1 (%)'].iloc[i]:.2f}%", ha='center', fontsize=9)

    # Biểu đồ 2: Per-class Accuracy — một cột cho mỗi nhãn
    per_class_cols = [f"{c} Acc (%)" for c in CLASS_NAMES]
    width_c = 0.8 / NUM_CLASSES
    offsets = (np.arange(NUM_CLASSES) - (NUM_CLASSES - 1) / 2) * width_c
    for k, (c_name, col) in enumerate(zip(CLASS_NAMES, per_class_cols)):
        axes[1].bar(x + offsets[k], df_res[col], width_c, label=c_name,
                    color=CLASS_COLORS[k % len(CLASS_COLORS)])
        for i in range(len(df_res)):
            axes[1].text(x[i] + offsets[k], df_res[col].iloc[i] + 0.3,
                         f"{df_res[col].iloc[i]:.1f}%", ha='center', fontsize=8)
    axes[1].set_ylabel("Tỉ lệ (%)", fontsize=11)
    axes[1].set_title(f"Độ chính xác trên từng nhãn ({', '.join(CLASS_NAMES)})",
                      fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_res["Model"], fontsize=11)
    axes[1].set_ylim(*bar_ylim([df_res[c] for c in per_class_cols]))
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    chart_path = OUT_DIR / "comparison_chart.png"
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Biểu đồ 3: Confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (mname, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
                    annot_kws={"size": 10})
        ax.set_title(f"Confusion Matrix: {mname}", fontsize=11, fontweight="bold")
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
    main()
