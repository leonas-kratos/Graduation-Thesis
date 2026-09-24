"""
analyze_static_range.py
=======================
Tính toán và phân tích thống kê khoảng cách (range) trên tập dữ liệu tĩnh static315G2.csv:
- Giá trị trung bình (Mean)
- Phương sai (Variance)
- Độ lệch chuẩn (Standard Deviation)
- Độ dao động cực đại - cực tiểu (Min, Max, Peak-to-Peak Range)
- Trung vị (Median), Tứ phân vị (Q25, Q75, IQR)
- Hệ số biến thiên (CV %)
Vẽ biểu đồ dao động khoảng cách (Time series & Boxplot/Histogram).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "result"
STATIC_OUT = RESULT_DIR / "static"
STATIC_OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "0: LOS (0x1001)",
    1: "1: Board (0x1002)",
    2: "2: Glass (0x1003)",
    3: "3: Wall (0x1004)"
}

COLORS = {
    0: "#1f77b4",
    1: "#2ca02c",
    2: "#ff7f0e",
    3: "#d62728"
}


def main():
    csv_path = DATA_DIR / "static315G2.csv"
    df = pd.read_csv(csv_path)

    print("=" * 80)
    print("PHÂN TÍCH THỐNG KÊ KHOẢNG CÁCH (RANGE) TRÊN TẬP DỮ LIỆU STATIC")
    print(f"Tổng số mẫu: {len(df):,} dòng | Đơn vị đo: milimét (mm)")
    print("=" * 80)

    rows = []
    for label in sorted(CLASS_NAMES.keys()):
        sub = df[df["Label"] == label]["range"].values
        mean_val = np.mean(sub)
        var_val = np.var(sub, ddof=1)
        std_val = np.std(sub, ddof=1)
        min_val = np.min(sub)
        max_val = np.max(sub)
        range_diff = max_val - min_val
        median_val = np.median(sub)
        q25 = np.percentile(sub, 25)
        q75 = np.percentile(sub, 75)
        iqr = q75 - q25
        cv = (std_val / mean_val) * 100

        rows.append({
            "Label": CLASS_NAMES[label],
            "Anchor": df[df["Label"] == label]["anchor_id"].iloc[0],
            "Số mẫu": len(sub),
            "Trung bình (mm)": round(mean_val, 2),
            "Trung bình (m)": round(mean_val / 1000, 3),
            "Phương sai (mm²)": round(var_val, 2),
            "Độ lệch chuẩn (mm)": round(std_val, 2),
            "Độ lệch chuẩn (cm)": round(std_val / 10, 2),
            "Min (mm)": int(min_val),
            "Max (mm)": int(max_val),
            "Dao động Max-Min (mm)": int(range_diff),
            "Dao động Max-Min (cm)": round(range_diff / 10, 1),
            "Trung vị (mm)": round(median_val, 2),
            "IQR (mm)": round(iqr, 2),
            "Hệ số CV (%)": round(cv, 2)
        })

    df_stats = pd.DataFrame(rows)
    stats_csv_path = STATIC_OUT / "range_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\nBẢNG THỐNG KÊ KHOẢNG CÁCH CHI TIẾT TỪNG TRƯỜNG HỢP:")
    print("-" * 80)
    display_cols = [
        "Label", "Số mẫu", "Trung bình (m)", "Phương sai (mm²)",
        "Độ lệch chuẩn (cm)", "Dao động Max-Min (cm)", "Hệ số CV (%)"
    ]
    print(df_stats[display_cols].to_string(index=False))
    print("-" * 80)

    # Vẽ biểu đồ dao động
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Đồ thị 1: Biến thiên khoảng cách theo chỉ số mẫu (Time-series fluctuation)
    ax1 = axes[0, 0]
    for label in sorted(CLASS_NAMES.keys()):
        sub = df[df["Label"] == label]["range"].values
        # Chuẩn hóa về độ lệch so với giá trị trung bình để so sánh trực tiếp độ rung (fluctuation)
        residual = sub - np.mean(sub)
        ax1.plot(residual, color=COLORS[label], alpha=0.7, linewidth=0.8,
                 label=f"{CLASS_NAMES[label]} (std={np.std(sub, ddof=1):.1f} mm)")
    ax1.set_title("1. Độ dao động khoảng cách quanh giá trị TB (Residual = Range - Mean)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Chỉ số mẫu liên tiếp (Sample Index)", fontsize=10)
    ax1.set_ylabel("Độ lệch so với TB (mm)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Đồ thị 2: Phân bố tần suất (Histogram / KDE) của độ dao động
    ax2 = axes[0, 1]
    for label in sorted(CLASS_NAMES.keys()):
        sub = df[df["Label"] == label]["range"].values
        residual = sub - np.mean(sub)
        sns.kdeplot(residual, ax=ax2, color=COLORS[label], fill=True, alpha=0.25,
                    linewidth=1.8, label=f"{CLASS_NAMES[label]}")
    ax2.set_title("2. Phân bố xác suất sai lệch (Error Distribution / KDE)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Độ lệch so với TB (mm)", fontsize=10)
    ax2.set_ylabel("Mật độ xác suất (Density)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Đồ thị 3: Boxplot so sánh độ lệch chuẩn và độ phân tán
    ax3 = axes[1, 0]
    box_data = []
    labels_list = []
    for label in sorted(CLASS_NAMES.keys()):
        sub = df[df["Label"] == label]["range"].values
        box_data.append(sub - np.mean(sub))
        labels_list.append(CLASS_NAMES[label].split()[1])

    bplot = ax3.boxplot(box_data, patch_artist=True, tick_labels=labels_list,
                        medianprops=dict(color="black", linewidth=1.5))
    for patch, label in zip(bplot["boxes"], sorted(CLASS_NAMES.keys())):
        patch.set_facecolor(COLORS[label])
        patch.set_alpha(0.6)
    ax3.set_title("3. Biểu đồ hộp (Boxplot) thể hiện ngoại lai & độ phân tán", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Độ lệch so với TB (mm)", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.6)

    # Đồ thị 4: So sánh Phương sai và Độ lệch chuẩn trực quan
    ax4 = axes[1, 1]
    labels_short = [CLASS_NAMES[l].split()[1] for l in sorted(CLASS_NAMES.keys())]
    stds = [r["Độ lệch chuẩn (cm)"] for r in rows]
    bars = ax4.bar(labels_short, stds, color=[COLORS[l] for l in sorted(CLASS_NAMES.keys())], alpha=0.75, width=0.5)
    for bar, std_val in zip(bars, stds):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{std_val:.2f} cm", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax4.set_title("4. Độ lệch chuẩn khoảng cách (Standard Deviation - cm)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Độ lệch chuẩn (cm)", fontsize=10)
    ax4.set_ylim(0, max(stds) * 1.25)
    ax4.grid(True, linestyle="--", alpha=0.6, axis="y")

    plt.suptitle("Phân tích Thống kê & Độ dao động Khoảng cách UWB (Static Dataset - 4,000 mẫu)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plot_path = STATIC_OUT / "range_fluctuation_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n-> Đã lưu bảng thống kê chi tiết vào: {stats_csv_path}")
    print(f"-> Đã lưu biểu đồ phân tích dao động vào: {plot_path}")


if __name__ == "__main__":
    main()
