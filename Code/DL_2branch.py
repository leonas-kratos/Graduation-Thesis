#!/usr/bin/env python3
"""
DL_2branch.py
=============
Huấn luyện mô hình Tiny 1D-CNN 2 nhánh (Phân loại 3 lớp + Hồi quy Range Bias)
theo quy trình 2 bước có đóng băng (freeze):
  1. Stage 1: Train backbone + nhánh phân loại (LOS, Board, Table) trên tập split_random_14sessions_phy7.npz.
  2. Stage 2: Đóng băng backbone & nhánh phân loại, chỉ train nhánh hồi quy trên quỹ đạo đường thẳng.
  3. Xuất trọng số .npz (đầy đủ w_cls, b_cls, w_bias, b_bias) và chạy đánh giá trên 3 quỹ đạo mẫu.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "Code"))
sys.path.insert(0, str(REPO_ROOT / "forPi"))

from split_io import load_split
from uwb_common import TinyCNNNumpyEngine


def load_eval_pipeline():
    ep_path = REPO_ROOT / "Code" / "eval_pipeline.py"
    spec = importlib.util.spec_from_file_location("ep", str(ep_path))
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    return ep


def filter_3cls(X, y):
    mask = np.isin(y, [0, 1, 4])
    Xf, yf = X[mask], y[mask]
    ymap = np.where(yf == 0, 0, np.where(yf == 1, 1, 2))
    return Xf, ymap


def export_2head_npz(model, scaler, out_path: Path):
    w_conv1, b_conv1 = model.get_layer("conv1").get_weights()
    gamma_bn1, beta_bn1, mean_bn1, var_bn1 = model.get_layer("bn1").get_weights()
    w_conv2, b_conv2 = model.get_layer("conv2").get_weights()
    gamma_bn2, beta_bn2, mean_bn2, var_bn2 = model.get_layer("bn2").get_weights()
    w_dense, b_dense = model.get_layer("dense_shared").get_weights()
    w_bias, b_bias = model.get_layer("bias_regression").get_weights()
    w_cls, b_cls = model.get_layer("class_prediction").get_weights()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        w_conv1=w_conv1, b_conv1=b_conv1,
        gamma_bn1=gamma_bn1, beta_bn1=beta_bn1, mean_bn1=mean_bn1, var_bn1=var_bn1,
        w_conv2=w_conv2, b_conv2=b_conv2,
        gamma_bn2=gamma_bn2, beta_bn2=beta_bn2, mean_bn2=mean_bn2, var_bn2=var_bn2,
        w_dense=w_dense, b_dense=b_dense,
        w_bias=w_bias, b_bias=b_bias,
        w_cls=w_cls, b_cls=b_cls,
    )


def main():
    ep = load_eval_pipeline()

    # --- STAGE 1: Train Classification (Backbone + class_prediction) ---
    split_file = Path("Data/splits/split_random_14sessions_phy7.npz")
    payload = load_split(str(split_file), "random", "dynamic")

    X_tr, y_tr = filter_3cls(payload["X_tr"], payload["y_tr"])
    X_va, y_va = filter_3cls(payload["X_va"], payload["y_va"])
    X_te, y_te = filter_3cls(payload["X_te"], payload["y_te"])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    model = ep.build_fgo_ekf_multitask_model(num_classes=3)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={
            "bias_regression": tf.keras.losses.Huber(delta=100.0),
            "class_prediction": "sparse_categorical_crossentropy",
        },
        loss_weights={"bias_regression": 0.0, "class_prediction": 1.0},
        metrics={"class_prediction": "accuracy"},
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_class_prediction_accuracy",
        mode="max",
        patience=10,
        restore_best_weights=True,
    )
    model.fit(
        X_tr_s,
        {"bias_regression": np.zeros(len(y_tr)), "class_prediction": y_tr},
        validation_data=(X_va_s, {"bias_regression": np.zeros(len(y_va)), "class_prediction": y_va}),
        epochs=35,
        batch_size=64,
        verbose=0,
        callbacks=[es],
    )

    acc_before = model.evaluate(
        X_te_s,
        {"bias_regression": np.zeros(len(y_te)), "class_prediction": y_te},
        verbose=0,
        return_dict=True,
    )["class_prediction_accuracy"]
    print(f"[Stage 1] Cls Acc before freeze: {acc_before * 100:.2f}%")

    # --- STAGE 2 & 3: Freeze Backbone + Cls, Train Regression & Eval 3 Trajectories ---
    def train_stage2_and_adapt(X_str_scaled, y_str, sc_ep):
        X_str_raw = X_str_scaled * sc_ep.scale_ + sc_ep.mean_
        X_str_s = scaler.transform(X_str_raw)

        for layer in model.layers:
            if layer.name != "bias_regression":
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(5e-3),
            loss={
                "bias_regression": tf.keras.losses.Huber(delta=100.0),
                "class_prediction": "sparse_categorical_crossentropy",
            },
            loss_weights={"bias_regression": 1.0, "class_prediction": 0.0},
            metrics={"class_prediction": "accuracy"},
        )
        model.fit(
            X_str_s,
            {"bias_regression": y_str, "class_prediction": np.zeros(len(y_str))},
            epochs=50,
            batch_size=64,
            verbose=0,
            shuffle=True,
        )

        acc_after = model.evaluate(
            X_te_s,
            {"bias_regression": np.zeros(len(y_te)), "class_prediction": y_te},
            verbose=0,
            return_dict=True,
        )["class_prediction_accuracy"]
        print(f"[Stage 2] Cls Acc after freeze+reg: {acc_after * 100:.2f}%")

        out_npz = REPO_ROOT / "forPi" / "models" / "fgo_ekf_weights_numpy_2head_frozen.npz"
        export_2head_npz(model, scaler, out_npz)
        print(f"[+] Saved 2-head weights to: {out_npz}")

        eng = TinyCNNNumpyEngine(str(out_npz))

        class TwoHeadAdapter:
            layers = []

            def count_params(self):
                return model.count_params()

            def predict(self, X_sc, **kwargs):
                X_raw = X_sc * sc_ep.scale_ + sc_ep.mean_
                biases, probs_list = [], []
                for x in X_raw:
                    b, p = eng.predict(x)
                    biases.append([b])
                    probs_list.append(p)
                return [np.array(biases, dtype=np.float32), np.array(probs_list, dtype=np.float32)]

        return TwoHeadAdapter()

    ep.train_fgo_ekf_model = train_stage2_and_adapt
    ep.export_fgo_ekf_artifacts = lambda m, sc: None
    ep.main()


if __name__ == "__main__":
    main()
