"""
train_model.py
==============
Gộp bộ dữ liệu ĐỘNG trong Data/ (LOS_315G2, BOARD_315G2, GLASS_315G2, NLOS_315G2, TABLE_315G2):
  - Tự dò mọi file CSV trong Data/ và LOẠI BỎ hoàn toàn các file đo tĩnh (*Static*)
  - Trích xuất 50 đặc trưng CIR theo cửa sổ FP: CIR[FP_IDX-2 .. FP_IDX+47]
  - Phân chia 60% Train, 20% Val, 20% Test
  - Xáo trộn thứ tự bên trong từng tập
  - Huấn luyện SPaG-Net multi-class (5 nhãn: LOS, Board, Glass, Wall, Table)
  - Tuỳ chọn --labels: chỉ học một TẬP CON các nhãn (ví dụ --labels 0,3 = LOS và
    Wall). Phép chia đã đóng băng được LỌC theo tập nhãn chứ không dựng lại, nên
    kết quả của thí nghiệm ít lớp so sánh được trực tiếp với thí nghiệm đủ lớp.
    Xem thêm --help.
  - Gập mô hình (Folded SPaG-Net)
  - Lượng hóa Full-Integer INT8 PTQ
  - Lưu kết quả vào result/combined_<N>files_<chế độ chia>/

Hai chế độ chia tập (SPLIT_MODE):
  - "block"  : mỗi file cắt thành 3 khối LIÊN TỤC theo thứ tự thời gian
               (60% đầu → Train, 20% giữa → Val, 20% cuối → Test). Tập test là
               một đoạn phiên đo mà mô hình chưa từng thấy vùng lân cận.
  - "random" : shuffle toàn bộ rồi chia stratified (cách cũ). Xem thêm ``SPLIT_MODE`` bên dưới.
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

# ── Nạp dữ liệu & chia tập: do split_io.py sở hữu ─────────────────────────────
# Việc đọc CSV và chia tập đã chuyển hẳn sang ``split_io.py`` (nguồn sự thật duy
# nhất), và phép chia được ĐÓNG BĂNG thành ``Data/splits/*.npz``. Script này chỉ
# còn ĐỌC lại, không tự chia — nhờ vậy kết quả truy vết được, và hai script huấn
# luyện không thể âm thầm lệch nhau. Chưa có npz thì chạy:
#     python3 Code/make_split.py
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
# Tỉ lệ chia KHÔNG còn ở đây: nó thuộc về split_io và đã được đóng băng vào npz.
SPLIT_MODE   = "block"   # "block" = chia khối liên tục | "random" = shuffle rồi chia stratified

# ── Tập test ──────────────────────────────────────────────────────────────────
# "dynamic" = giữ 20% cuối mỗi phiên động làm test (mặc định)
# "static"  = train+val trên TOÀN BỘ dữ liệu động, test trên gộp 4 file đo tĩnh
TEST_SOURCE  = "dynamic"

# ── Thư mục kết quả ───────────────────────────────────────────────────────────
# Thẻ đặc trưng + nguồn test nằm trong tên thư mục để các cấu hình không ghi đè
# nhau. ``PHY_TAG`` đến từ split_io (ở đó nó suy từ chính bộ cột) — KHÔNG định
# nghĩa lại ở đây, nếu không nó sẽ đè lên bản import và làm sai cả tên thư mục
# lẫn số chiều N_IN.
# ``SESS_TAG`` chỉ khác rỗng khi một lớp có nhiều phiên đo: bộ Day 1 (5 lớp × 1
# phiên) vẫn ghi vào đúng thư mục cũ, còn bộ gộp nhiều ngày ghi ra thư mục mới
# nên kết quả đã có không bị ghi đè.
# Tên còn phụ thuộc tập nhãn (``--labels``) nên nó được dựng trong ``main`` chứ
# không phải ở đây: chạy trên tập nhãn con ghi ra thư mục riêng, không đè lên kết
# quả đủ 5 lớp (``sub.tag`` rỗng khi học đủ nhãn, nên tên cũ giữ nguyên).
def mode_name(sub):
    """Tên thư mục kết quả cho tập nhãn ``sub`` (một ``LabelSubset``)."""
    if TEST_SOURCE == "static":
        return f"statictest{PHY_TAG}{sub.tag}"
    return f"combined_{NUM_CLASSES}files{SESS_TAG}_{SPLIT_MODE}{PHY_TAG}{sub.tag}"

# ── Siêu tham số mô hình ──────────────────────────────────────────────────────
PCA_N        = 50
L1_GATE      = 1e-2
GATE_OPEN_THR = 0.10
HIDDEN       = [64, 64, 32]
DROPOUT      = 0.40
L2_REG       = 3e-3
BATCH_SIZE   = 256
EPOCHS       = 200
LR           = 1e-3
ES_PAT       = 15
CALIB_N      = 500

# Trọng số lớp khi huấn luyện. Lớp 3 (Wall) là lớp khó nhất — nó là lớp DUY NHẤT
# mà các phiên đo khác nhau rõ về cự ly, và trong cả ba phép chia nó luôn có recall
# thấp nhất (≈58–72% so với 91–99% của ba lớp kia). Nâng trọng số lớp này lên 1,5
# đẩy mô hình chú ý hơn vào nó, đổi lại có thể mất chút độ chính xác ở ba lớp dễ.
# Keras hiểu dict {chỉ_số_lớp: trọng_số}; lớp không có mặt mặc định là 1,0.
CLASS_WEIGHT = None


# ══════════════════════════════════════════════════════════════════════════════
# Định nghĩa mô hình
# ══════════════════════════════════════════════════════════════════════════════
@tf.keras.utils.register_keras_serializable(package="custom")
class PCAGate(tf.keras.layers.Layer):
    """Cổng học được trên các thành phần PCA.

    ``n_trainable`` phần tử đầu là tham số huấn luyện (các PC của CIR);
    phần còn lại đi thẳng qua với hệ số 1 — dùng cho đặc trưng kênh, vốn
    không qua PCA nên không được để cổng L1 co chúng về 0.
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
        """Vector cổng đầy đủ độ dài ``n`` (phần huấn luyện + phần hằng số 1)."""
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


def build_spag_net(p_matrix, num_classes=None):
    """SPaG-Net trên đầu vào N_IN chiều: [50 mẫu CIR | các đặc trưng kênh].

    ``num_classes`` là số nhãn ĐANG HỌC (mặc định: đủ bộ nhãn của dữ liệu). Truyền
    tường minh chứ không đọc thẳng ``NUM_CLASSES`` vì đối số mặc định của hàm được
    chốt lúc ĐỊNH NGHĨA hàm — tập nhãn con chỉ biết được lúc chạy.

    PCA Gate chỉ áp lên 50 mẫu CIR (đúng ngữ nghĩa SPaG-Net); đặc trưng kênh
    đi thẳng vào tầng ``dense_1``.

    Thay vì cắt tensor bằng ``Lambda`` (dễ gây rắc rối khi convert TFLite), tầng
    ``pca_projection`` được mở rộng thành ma trận khối ``blockdiag(Pw, I₇)``:
    ``W @ [cir ; phy] = [Pw @ cir ; phy]`` — tương đương phép cắt nhưng chỉ là
    một tầng Dense thông thường, an toàn cho lượng hóa INT8.
    """
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    inp = tf.keras.Input(shape=(N_IN,), name="cir_raw")

    W = np.zeros((N_IN, N_IN), dtype=np.float32)
    W[:N_CIR, :N_CIR] = p_matrix        # khối PCA cho 50 mẫu CIR
    if USE_PHY:
        W[N_CIR:, N_CIR:] = np.eye(N_PHY)   # đặc trưng kênh đi thẳng qua

    pl    = tf.keras.layers.Dense(N_IN, use_bias=False, trainable=False,
                                  name="pca_projection")(inp)
    gated = PCAGate(N_IN, n_trainable=N_CIR, l1=L1_GATE, name="pca_gate")(pl)
    x = gated
    reg = tf.keras.regularizers.l2(L2_REG) if L2_REG > 0 else None
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, kernel_regularizer=reg, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg, name="output")(x)
    m   = tf.keras.Model(inp, out, name=f"SPaG_Net_{num_classes}classes")
    m.get_layer("pca_projection").set_weights([W])
    return m


def build_folded_net(num_classes=None):
    """SPaG-Net đã gập (bỏ PCA + gate) — dùng để lượng hóa INT8.

    ``num_classes`` như ở ``build_spag_net``: số nhãn đang học của lần chạy này.
    """
    num_classes = NUM_CLASSES if num_classes is None else num_classes
    inp = tf.keras.Input(shape=(N_IN,), name="cir_raw")
    x   = inp
    for i, u in enumerate(HIDDEN, 1):
        x = tf.keras.layers.Dense(u, name=f"dense_{i}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{i}")(x)
        x = tf.keras.layers.Dropout(DROPOUT, name=f"drop_{i}")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="output")(x)
    return tf.keras.Model(inp, out, name=f"SPaG_Net_Folded_{num_classes}classes")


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
def parse_args(argv=None):
    """Đối số dòng lệnh. Không truyền ``--labels`` = học đủ bộ nhãn (như cũ)."""
    ap = argparse.ArgumentParser(
        description="Huấn luyện SPaG-Net trên cửa sổ CIR đã đóng băng.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Ví dụ:
  python3 Code/train_model.py                  # học đủ nhãn của bộ dữ liệu
  python3 Code/train_model.py --labels 0,3     # chỉ LOS (0) và Wall (3)
  python3 Code/train_model.py --labels 0,3 --dry-run   # xem trước, không huấn luyện

Ghi chú về --labels: phép chia đã đóng băng trong Data/splits/ được LỌC theo tập
nhãn chứ không dựng lại, nên các mẫu của thí nghiệm ít lớp nằm đúng ở tập
train/val/test như ở thí nghiệm đủ lớp — bảng kết quả vì thế so sánh được với nhau.
""")
    ap.add_argument("-l", "--labels", default=None, metavar="DS",
                    help="Danh sách nhãn muốn dự đoán, cách nhau bằng dấu phẩy "
                         "(ví dụ 0,3,4). Bỏ trống = học đủ bộ nhãn. "
                         "Nhãn được ánh xạ lại về 0..n-1 theo thứ tự tăng dần.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nạp dữ liệu, lọc theo --labels và dựng mô hình để kiểm tra "
                         "kích thước đầu ra, rồi thoát — không huấn luyện, không ghi kết quả")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sub  = LabelSubset(parse_labels(args.labels))   # lỗi --labels thoát ra ngay tại đây
    # Trọng số lớp viết theo NHÃN GỐC (xem CLASS_WEIGHT ở đầu file); đổi sang chỉ
    # số lớp của tập nhãn đang học trước khi đưa cho Keras.
    class_weight = remap_class_weight(CLASS_WEIGHT, sub)

    MODE    = mode_name(sub)
    OUT_DIR = RESULT_DIR / MODE
    if not args.dry_run:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    file_names = " + ".join(rel_data_path(p) for p, _, _ in DATA_FILES)
    feat_desc = (f"50 MẪU CIR + {N_PHY} ĐẶC TRƯNG VẬT LÝ (={N_IN}D)" if USE_PHY
                 else "50 MẪU CIR")
    src = (f"{NUM_CLASSES} LỚP / {N_SESSIONS} PHIÊN ĐO" if N_SESSIONS != NUM_CLASSES
           else f"{NUM_CLASSES} FILE")
    print("=" * 80)
    print(f"SPaG-Net | {src}: {file_names}")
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
    # Lọc theo tập nhãn (nếu có --labels) TRƯỚC mọi bước sau: chuẩn hoá, PCA, huấn
    # luyện đều chỉ thấy các lớp đang học, và nhãn đã ở dạng 0..n-1.
    if not sub.is_full:
        payload = subset_payload(payload, sub)
    X_tr_raw, y_tr = payload["X_tr"], payload["y_tr"]
    X_va_raw, y_va = payload["X_va"], payload["y_va"]
    X_te_raw, y_te = payload["X_te"], payload["y_te"]
    idx_tr, idx_va, idx_te = payload["idx_tr"], payload["idx_va"], payload["idx_te"]
    assert X_tr_raw.shape[1] == N_IN, \
        f"Đầu vào phải có {N_IN} đặc trưng, npz đang có {X_tr_raw.shape[1]}"

    # Gộp lại dữ liệu ĐỘNG chỉ để in thống kê mô tả — KHÔNG dùng để chia tập.
    # Chế độ test tĩnh không có mẫu động nào trong tập test, nên chỉ gộp train+val.
    _x = [X_tr_raw, X_va_raw] + ([X_te_raw] if TEST_SOURCE == "dynamic" else [])
    _y = [y_tr, y_va] + ([y_te] if TEST_SOURCE == "dynamic" else [])
    X_all, y_all = np.concatenate(_x, axis=0), np.concatenate(_y, axis=0)

    print(f"\n  • {N_CIR} mẫu CIR (cửa sổ FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1})")
    if USE_PHY:
        print(f"  • {N_PHY} đặc trưng vật lý: {', '.join(PHY_COLS)}")
    for c, cname in enumerate(sub.names):
        print(f"  Nhãn {cname}: {(y_all == c).sum():,} mẫu động")

    if USE_PHY:
        print(f"\n  Trung bình {N_PHY} đặc trưng vật lý theo từng nhãn (dữ liệu động):")
        hdr = f"    {'Nhãn':<12}" + "".join(f"{c:>13}" for c in PHY_COLS)
        print(hdr)
        for c, cname in enumerate(sub.names):
            m = X_all[y_all == c, N_CIR:].mean(axis=0)
            print(f"    {cname:<12}" + "".join(f"{v:>13,.0f}" for v in m))

    # ── 2. Chuẩn hoá — CHỈ fit trên tập Train ─────────────────────────────
    print("\n[BƯỚC 2: CHUẨN HOÁ] StandardScaler chỉ fit trên tập Train")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_va = scaler.transform(X_va_raw).astype(np.float32)
    X_te = scaler.transform(X_te_raw).astype(np.float32)

    # ── 5. PCA (chỉ trên 50 mẫu CIR, KHÔNG gồm đặc trưng kênh) ────────────
    print(f"\n[BƯỚC 3: PCA] Học {PCA_N} components trên {N_CIR} mẫu CIR của tập Train...")
    pca = PCA(n_components=PCA_N, random_state=SEED)
    pca.fit(X_tr[:, :N_CIR])
    P_matrix = pca.components_.T.astype(np.float32)   # (50, 50)
    print(f"  Phương sai tích lũy: {pca.explained_variance_ratio_.sum()*100:.2f}%")


    # ── 6. Huấn luyện SPaG-Net ────────────────────────────────────────────
    print(f"\n[BƯỚC 4: HUẤN LUYỆN] Batch={BATCH_SIZE}, Epochs={EPOCHS}")
    tf.keras.backend.clear_session()
    model = build_spag_net(P_matrix, num_classes=sub.n)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    # Chạy khô: dừng ở đây để kiểm tra tập nhãn/kích thước đầu ra mà không phải chờ
    # hết EPOCHS. Đây cũng là lưới an toàn cho --labels: gõ sai nhãn thì tốn vài
    # giây thay vì cả một lần huấn luyện rồi mới biết kết quả vô nghĩa.
    if args.dry_run:
        print(f"\n[DRY-RUN] Dừng trước khi huấn luyện — không ghi gì, "
              f"không tạo thư mục kết quả.")
        print(f"  Đầu ra mô hình : {model.output_shape} → {sub.n} lớp")
        print(f"  Nhãn học       : {sub.as_text()}")
        print(f"  Dữ liệu        : Train {len(X_tr):,} | Val {len(X_va):,} | "
              f"Test {len(X_te):,} mẫu × {X_tr.shape[1]} đặc trưng")
        print(f"  Thư mục kết quả: {OUT_DIR}")
        return

    cbs = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
        restore_best_weights=True, verbose=1
    )]
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=1,
              class_weight=class_weight)

    preds_spag = np.argmax(model.predict(X_te, verbose=0), axis=1)
    acc_spag   = accuracy_score(y_te, preds_spag) * 100
    print(f"\nSPaG-Net F32 Test Accuracy: {acc_spag:.2f}%")

    # ── 7. Gate analysis (chỉ trên các PC của CIR) ────────────────────────
    g_cir  = model.get_layer("pca_gate").get_weights()[0].astype(np.float32)
    g_abs  = np.abs(g_cir)
    n_open = int((g_abs / (g_abs.max() + 1e-12) > GATE_OPEN_THR).sum())
    print(f"PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{len(g_cir)}")

    # ── 8. Fold mô hình ───────────────────────────────────────────────────
    print("\n[BƯỚC 5: FOLD MODEL]")
    folded = build_folded_net(sub.n)
    for i in range(1, len(HIDDEN) + 1):
        folded.get_layer(f"bn_{i}").set_weights(model.get_layer(f"bn_{i}").get_weights())
        if i >= 2:
            folded.get_layer(f"dense_{i}").set_weights(model.get_layer(f"dense_{i}").get_weights())
    folded.get_layer("output").set_weights(model.get_layer("output").get_weights())

    W1, b1  = model.get_layer("dense_1").get_weights()
    Pw      = model.get_layer("pca_projection").get_weights()[0]   # (N_IN, N_IN) ma trận khối
    # Vector cổng đầy đủ: 50 gate CIR học được + 7 hệ số 1 cho đặc trưng vật lý
    g_full  = model.get_layer("pca_gate").gate_full().numpy().astype(np.float32)
    W1_fold = (Pw @ (g_full[:, None] * W1)).astype(np.float32)
    folded.get_layer("dense_1").set_weights([W1_fold, b1])

    preds_fold = np.argmax(folded.predict(X_te, verbose=0), axis=1)
    acc_fold   = accuracy_score(y_te, preds_fold) * 100
    fold_delta = abs(acc_fold - acc_spag)
    print(f"Folded F32 Accuracy: {acc_fold:.2f}% | Fold delta: {fold_delta:.4f} pp")

    # ── 9. TFLite F32 & INT8 ──────────────────────────────────────────────
    print("\n[BƯỚC 6: TFLITE CONVERSION & EVAL]")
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
    rep_fold = classification_report(y_te, preds_fold, target_names=sub.names, digits=4, output_dict=True)
    rep_i8   = classification_report(y_te, preds_i8,   target_names=sub.names, digits=4, output_dict=True)

    total_test     = len(y_te)
    total_corr_f32 = int((preds_fold == y_te).sum())
    total_corr_i8  = int((preds_i8   == y_te).sum())

    rows = []
    for c_idx, c_name in enumerate(sub.names):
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
        "F32_Accuracy (%)":   round(np.mean([r["F32_Accuracy (%)"]  for r in rows[:sub.n]]), 2),
        "INT8_Correct": "-",
        "INT8_Accuracy (%)":  round(np.mean([r["INT8_Accuracy (%)"] for r in rows[:sub.n]]), 2),
        "F32_Precision (%)":  round(rep_fold["macro avg"]["precision"] * 100, 2),
        "F32_Recall (%)":     round(rep_fold["macro avg"]["recall"]    * 100, 2),
        "F32_F1 (%)":         round(rep_fold["macro avg"]["f1-score"]  * 100, 2),
        "INT8_Precision (%)": round(rep_i8["macro avg"]["precision"]   * 100, 2),
        "INT8_Recall (%)":    round(rep_i8["macro avg"]["recall"]      * 100, 2),
        "INT8_F1 (%)":        round(rep_i8["macro avg"]["f1-score"]    * 100, 2),
    })

    df_per_label = pd.DataFrame(rows)
    df_per_label.to_csv(OUT_DIR / "per_label_metrics.csv", index=False)

    plot_confusion_matrix(cm_fold, sub.names,
        f"Confusion Matrix (F32 Folded) – {MODE}", OUT_DIR / f"cm_{MODE}_f32.png")
    plot_confusion_matrix(cm_i8, sub.names,
        f"Confusion Matrix (INT8) – {MODE}",       OUT_DIR / f"cm_{MODE}_int8.png")

    # ── 11. Summary ───────────────────────────────────────────────────────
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
KẾT QUẢ: {MODE.upper()} | {len(X_all):,} MẪU ĐỘNG | CỬA SỔ CIR: FP-{FP_OFFSET_PRE}..FP+{FP_OFFSET_POST-1}
================================================================================
Quy trình: Gộp {N_SESSIONS} phiên đo động / {NUM_CLASSES} lớp (bỏ qua file đo tĩnh) → {split_desc}
Tập nhãn học: {sub.as_text()}  ({sub.n}/{NUM_CLASSES} lớp)
Đầu vào ({N_IN} chiều): {feat_desc}
Kích thước: Train {n_train:,} | Val {n_val:,} | Test {n_test:,}
  (Test lấy từ: {'các file đo TĨNH' if TEST_SOURCE == 'static' else '20% cuối mỗi phiên động'})
Số PC mở (|g|/max > {GATE_OPEN_THR}): {n_open}/{N_CIR}
Fold delta: {fold_delta:.4f} pp

ĐỘ CHÍNH XÁC TỪNG NHÃN (F32 vs INT8):
{'-' * 80}
"""
    for r in rows[:sub.n]:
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
        "split_mode":     SPLIT_MODE,
        "test_source":    TEST_SOURCE,
        # Các lần chạy khác tập nhãn có cùng bộ dữ liệu nên "files" giống nhau;
        # "labels" mới là thứ phân biệt chúng trong overall_comparison.csv.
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
    try:
        main()
    except ValueError as e:
        # Chủ yếu là --labels gõ sai (xem parse_labels/LabelSubset). In gọn một
        # dòng thay vì traceback: đây là lỗi đối số, không phải lỗi lập trình.
        print(f"\n[LỖI] {e}", file=sys.stderr)
        sys.exit(2)
