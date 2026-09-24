"""
exp_mlp_capacity.py
===================
MLP thường tăng tham số lên có đuổi kịp SPaG-Net không?

Bối cảnh
--------
Trên cùng phép chia khối 60/20/20, SPaG-Net được 90,42% còn MLP thường (64,64,32)
chỉ 80,58%. Câu hỏi tự nhiên: chênh lệch đó là do **kiến trúc** hay chỉ do **số
tham số**? Nếu chỉ cần tăng độ rộng là bằng, thì đóng góp của SPaG-Net không nằm
ở kiến trúc, và luận điểm TinyML của khóa luận yếu đi đáng kể.

Điểm thuận lợi: trong ``compare_models.py``, ``build_mlp`` và ``build_spag_net``
dùng **cùng một thân mạng y hệt** ``[64,64,32]`` + BN + ReLU + Dropout(0.25);
chúng chỉ khác **đường vào**. Nhờ vậy so sánh là sạch.

Bảy nhánh
---------
1-5. MLP thường, độ rộng tăng dần          → quan hệ "tham số ↔ độ chính xác"
6.   SPaG-Net nhưng ĐÓNG BĂNG cổng (g=1)   → cô lập vai trò của CỔNG HỌC ĐƯỢC
7.   SPaG-Net đầy đủ (tham chiếu)

Từ đó tách được ba câu hỏi riêng:
    (1) vs (6): phép chiếu PCA mang lại bao nhiêu?
    (6) vs (7): cổng học được mang lại bao nhiêu?
    (1) vs (5): chỉ tăng tham số thì được bao nhiêu?

Hai nhánh đối chứng: nhánh 1 phải tái lập ≈80,58% và nhánh 7 ≈90,42% của
``compare_models.py``. Nếu lệch, phép mô phỏng kiến trúc ở đây sai — dừng lại.

Kết quả ghi vào /tmp/exp_mlp_capacity/ (không đụng vào result/ của khóa luận).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from split_io import (
    SEED, N_CIR, N_IN, CLASS_NAMES, USE_PHY, PHY_COLS,
    NUM_CLASSES, build_split, split_path,
)
from compare_models import build_mlp, build_spag_net

OUT = Path("/tmp/exp_mlp_capacity")
OUT.mkdir(parents=True, exist_ok=True)

# Giao thức huấn luyện — sao y compare_models.py để so sánh được
BATCH_SIZE = 256
EPOCHS     = 150
LR         = 1e-3
ES_PAT     = 25
DROPOUT    = 0.25

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


def build_mlp_widths(widths, input_dim=N_IN, num_classes=NUM_CLASSES,
                     dropout=DROPOUT, tag=""):
    """Bản sao của ``build_mlp`` với độ rộng tuỳ biến.

    Sao y cấu trúc Dense→BN→ReLU→Dropout của ``compare_models.build_mlp``; chỉ
    khác là nhận tuple độ rộng. Nhánh đối chứng (64,64,32) phải cho đúng số của
    ``build_mlp`` — đó là phép kiểm tra bản sao này có trung thực không.
    """
    inp = tf.keras.Input(shape=(input_dim,), name="mlp_input")
    x = inp
    for i, u in enumerate(widths, 1):
        x = tf.keras.layers.Dense(u, name=f"mlp_dense_{i}{tag}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"mlp_bn_{i}{tag}")(x)
        x = tf.keras.layers.ReLU(name=f"mlp_relu_{i}{tag}")(x)
        x = tf.keras.layers.Dropout(dropout, name=f"mlp_drop_{i}{tag}")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax",
                                name=f"mlp_output{tag}")(x)
    return tf.keras.Model(inp, out, name="MLP")


def n_trainable(model) -> int:
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))


def train_and_eval(builder, X_tr, y_tr, X_va, y_va, X_te, y_te, label):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    model = builder()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=ES_PAT, min_delta=1e-5,
        restore_best_weights=True, verbose=0)

    t0 = time.perf_counter()
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                     epochs=EPOCHS, batch_size=BATCH_SIZE,
                     callbacks=[es], verbose=0)
    dt = time.perf_counter() - t0

    pred = np.argmax(model.predict(X_te, batch_size=BATCH_SIZE, verbose=0), axis=1)
    acc  = accuracy_score(y_te, pred) * 100
    _, _, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro")

    per = {}
    for c, cname in enumerate(CLASS_NAMES):
        sel = (y_te == c)
        per[cname] = float((pred[sel] == c).mean() * 100) if sel.any() else 0.0

    return {
        "Nhánh": label,
        "Tham số": model.count_params(),
        "Tham số học được": n_trainable(model),
        "Acc (%)": round(acc, 2),
        "Macro-F1 (%)": round(f1 * 100, 2),
        **{f"{k} (%)": round(v, 2) for k, v in per.items()},
        "Epochs": len(hist.history["loss"]),
        "Thời gian (s)": round(dt, 1),
        "pred": pred,
    }


def main():
    feat = (f"{N_CIR} CIR + {len(PHY_COLS)} kênh = {N_IN}D"
            if USE_PHY else f"{N_CIR} CIR = {N_IN}D")
    print("=" * 96)
    print("THÍ NGHIỆM: TĂNG THAM SỐ MLP THƯỜNG CÓ ĐUỔI KỊP SPaG-Net KHÔNG?")
    print(f"Đầu vào: {feat} | Phép chia: KHỐI 60/20/20 (giống hệt compare_models)")
    print(f"Giao thức: Adam({LR}, clipnorm=1.0), batch={BATCH_SIZE}, "
          f"epochs≤{EPOCHS}, early-stop patience={ES_PAT}")
    print("=" * 96)

    # Dùng ĐÚNG phép chia đã đóng băng, không tự chia lại
    payload = build_split("block", "dynamic", verbose=False)
    X_tr, y_tr = payload["X_tr"], payload["y_tr"]
    X_va, y_va = payload["X_va"], payload["y_va"]
    X_te, y_te = payload["X_te"], payload["y_te"]
    print(f"\nPhép chia: train {len(y_tr):,} | val {len(y_va):,} | test {len(y_te):,}")

    # Chuẩn hoá + PCA — đúng như compare_models: chỉ fit trên tập TRAIN
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    pca = PCA(n_components=N_CIR, random_state=SEED)
    pca.fit(X_tr_s[:, :N_CIR])
    P_matrix = pca.components_.T.astype(np.float32)
    print(f"PCA: {N_CIR} thành phần, phương sai tích luỹ "
          f"{pca.explained_variance_ratio_.sum()*100:.2f}%\n")

    # ── Các nhánh ─────────────────────────────────────────────────────────
    widths_list = [(64, 64, 32), (128, 128, 64), (256, 256, 128),
                   (512, 512, 256), (1024, 1024, 512)]

    arms = []
    for w in widths_list:
        arms.append((f"MLP {w}", lambda w=w: build_mlp_widths(w)))
    # SPaG-Net với cổng ĐÓNG BĂNG (g giữ nguyên = 1) → cô lập vai trò cổng
    arms.append(("SPaG (cổng đóng băng)", lambda: _frozen_gate_spag(P_matrix)))
    arms.append(("SPaG (đầy đủ)",          lambda: build_spag_net(P_matrix)))

    rows = []
    for label, builder in arms:
        print(f"▶ {label} ...", flush=True)
        r = train_and_eval(builder, X_tr_s, y_tr, X_va_s, y_va,
                           X_te_s, y_te, label)
        r.pop("pred")
        rows.append(r)
        print(f"   → {r['Acc (%)']:.2f}%  ({r['Tham số']:,} tham số, "
              f"{r['Epochs']} epochs, {r['Thời gian (s)']}s)")

    df = pd.DataFrame(rows)
    csv = OUT / "mlp_capacity.csv"
    df.to_csv(csv, index=False)

    print("\n" + "=" * 96)
    print("KẾT QUẢ")
    print("=" * 96)
    cols = ["Nhánh", "Tham số", "Tham số học được", "Acc (%)", "Macro-F1 (%)",
            "Epochs", "Thời gian (s)"] + [f"{c} (%)" for c in CLASS_NAMES]
    print(df[cols].to_string(index=False))
    print("=" * 96)
    print(f"\nĐã ghi {csv}")

    # ── Kiểm tra bản sao kiến trúc có trung thực không ────────────────────
    print("\nĐỐI CHIẾU VỚI compare_models.py (sai lệch nghĩa là bản sao sai):")
    print("  MLP (64,64,32)      : mong đợi ≈80,58%")
    print("  SPaG (đầy đủ)       : mong đợi ≈90,42%")

    # ── Phân tích ─────────────────────────────────────────────────────────
    mlp_rows = df[df["Nhánh"].str.startswith("MLP")]
    best_mlp = mlp_rows.loc[mlp_rows["Acc (%)"].idxmax()]
    spag = df[df["Nhánh"] == "SPaG (đầy đủ)"].iloc[0]
    froz = df[df["Nhánh"] == "SPaG (cổng đóng băng)"].iloc[0]
    base = mlp_rows.iloc[0]

    print("\n" + "=" * 96)
    print("PHÂN TÍCH")
    print("=" * 96)
    print(f"  MLP rộng nhất ({best_mlp['Nhánh']}, {best_mlp['Tham số']:,} tham số): "
          f"{best_mlp['Acc (%)']:.2f}%")
    print(f"  SPaG đầy đủ ({spag['Tham số']:,} tham số): {spag['Acc (%)']:.2f}%")
    print(f"  → chênh lệch: {spag['Acc (%)'] - best_mlp['Acc (%)']:+.2f} điểm "
          f"(SPaG {'hơn' if spag['Acc (%)'] > best_mlp['Acc (%)'] else 'kém'})")
    print(f"\n  Tăng tham số MLP {base['Tham số']:,} → {best_mlp['Tham số']:,} "
          f"({best_mlp['Tham số']/base['Tham số']:.1f}×) đổi "
          f"{base['Acc (%)']:.2f}% → {best_mlp['Acc (%)']:.2f}% "
          f"({best_mlp['Acc (%)'] - base['Acc (%)']:+.2f} điểm)")
    print(f"\n  Tách nguồn gốc lợi thế của SPaG:")
    print(f"    • Phép chiếu PCA (MLP → SPaG cổng đóng băng): "
          f"{froz['Acc (%)'] - base['Acc (%)']:+.2f} điểm")
    print(f"    • Cổng học được (đóng băng → đầy đủ):        "
          f"{spag['Acc (%)'] - froz['Acc (%)']:+.2f} điểm")
    print("=" * 96)


def _frozen_gate_spag(P_matrix):
    """SPaG-Net với cổng bị đóng băng ở giá trị khởi tạo (=1)."""
    m = build_spag_net(P_matrix)
    m.get_layer("pca_gate").trainable = False
    return m


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[LỖI] {type(e).__name__}: {e}", file=sys.stderr)
        raise
