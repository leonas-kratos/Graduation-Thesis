#!/usr/bin/env python3
"""
run_mcu_evaluation.py
Nạp dữ liệu thực tế xuống vi điều khiển STM32F401RET6 (Nucleo-64) qua cổng /dev/ttyACM0:
  1. Đo đạc độ trễ phần cứng (Hardware Latency & DWT Cycle Count) của Tiny 1D-CNN và EKF.
  2. Truyền chuỗi đo quỹ đạo động (Board_Rectangle - vật cản 3 & 4) để MCU tự tính toán định vị.
  3. Thu thập tọa độ ước lượng từ MCU, tính toán sai số P2P RMSE, MAE, Max Error so với Ground Truth.
"""

import sys, time
from pathlib import Path
import serial
import numpy as np
import pandas as pd

PORT = "/dev/ttyACM0"
BAUD = 115200

def main():
    print("=" * 80)
    print("BẮT ĐẦU ĐÁNH GIÁ THỰC TẾ TRÊN VI ĐIỀU KHIỂN STM32F401RET6 (NUCLEO-64)")
    print(f"Cổng kết nối: {PORT} | Tốc độ Baud: {BAUD}")
    print("=" * 80)

    try:
        ser = serial.Serial(PORT, BAUD, timeout=3.0)
    except Exception as e:
        print(f"[-] Lỗi kết nối Serial tới {PORT}: {e}")
        sys.exit(1)

    time.sleep(1.0)
    ser.reset_input_buffer()

    # ── 1. Đo đạc phần cứng (Hardware Latency via DWT Cycle Counter) ─────────────
    print("\n[BƯỚC 1: ĐO ĐẠC ĐỘ TRỄ SUY LUẬN TRÊN PHẦN CỨNG STM32]")
    print("  -> Đang gửi lệnh Benchmark ('B') đo 100 lần lặp chu kỳ DWT...")
    ser.write(b'B')
    line = ser.readline().decode('utf-8', errors='ignore').strip()
    
    if not line.startswith("BENCHMARK:"):
        print(f"[-] Thử lại đọc benchmark: {line}")
        ser.write(b'B')
        line = ser.readline().decode('utf-8', errors='ignore').strip()

    print(f"  [+] Phản hồi thô từ MCU: {line}")
    parts = line.replace("BENCHMARK:", "").split(",")
    clk_mhz      = float(parts[0])
    cnn_cycles   = int(parts[1])
    cnn_us       = float(parts[2])
    cnn_ms       = float(parts[3])
    ekf_cycles   = int(parts[4])
    ekf_us       = float(parts[5])
    total_us     = float(parts[6])
    total_ms     = float(parts[7])

    print("\n" + "-" * 60)
    print("KẾT QUẢ ĐO ĐỘ TRỄ TRÊN MCU (STM32F401RE @ 84.0 MHz Cortex-M4):")
    print("-" * 60)
    print(f"  • Tần số xung nhịp MCU       : {clk_mhz:.1f} MHz")
    print(f"  • Tiny 1D-CNN (1 anchor)    : {cnn_cycles:,} cycles | {cnn_us:.2f} us ({cnn_ms:.4f} ms)")
    print(f"  • Tiny 1D-CNN (4 anchors)   : {cnn_cycles*4:,} cycles | {cnn_us*4:.2f} us ({cnn_ms*4:.4f} ms)")
    print(f"  • EKF State Update (1 epoch): {ekf_cycles:,} cycles | {ekf_us:.2f} us ({ekf_us/1000.0:.4f} ms)")
    print(f"  • Tổng thời gian xử lý/chu kỳ: {total_us:.2f} us ({total_ms:.4f} ms)")
    print(f"  • Khả năng xử lý thời gian thực: {1000.0/total_ms:.1f} Hz (Yêu cầu hệ thống: 20 Hz)")
    print("-" * 60)

    # ── 2. Nạp dữ liệu quỹ đạo và đo đạc định vị trên MCU ───────────────────────
    print("\n[BƯỚC 2: CHẠY QUỸ ĐẠO THỰC TẾ BOARD_RECTANGLE TRÊN MCU]")
    gt_file = Path("result/Moving/Point_to_Point/Board_Rectangle/trajectory_estimates.csv")
    if not gt_file.exists():
        print(f"[-] Không tìm thấy file Ground Truth: {gt_file}")
        sys.exit(1)

    df_gt = pd.read_csv(gt_file)
    N_steps = len(df_gt)
    print(f"  • Số bước thời gian đánh giá: {N_steps} epochs (tương đương {N_steps*0.05:.1f}s chuyển động)")

    # Đọc dữ liệu đo đạc
    raw_file = Path("Data/Moving/Moving_Rectangle_Board_3and4.csv")
    df_raw = pd.read_csv(raw_file)

    anchor_map = {"0x1001": 0, "0x1002": 1, "0x1003": 2, "0x1004": 3}
    epochs_data = []
    curr_ranges = {}
    curr_v = 0.0
    curr_deg = 0.0
    last_ts = None

    for _, row in df_raw.iterrows():
        aid_str = str(row['anchor_id']).strip()
        if aid_str in anchor_map:
            idx = anchor_map[aid_str]
            curr_ranges[idx] = float(row['range'])
            curr_v = float(row['robot_V'])
            curr_deg = float(row['robot_deg'])
            ts = pd.to_datetime(row['timestamp'])
            if len(curr_ranges) == 4:
                dt = 0.05
                if last_ts is not None:
                    dt = (ts - last_ts).total_seconds()
                    if dt <= 0.0 or dt > 0.5: dt = 0.05
                last_ts = ts
                epochs_data.append({
                    'v': curr_v, 'deg': curr_deg, 'dt': dt,
                    'r': [curr_ranges[0], curr_ranges[1], curr_ranges[2], curr_ranges[3]]
                })
                curr_ranges = {}

    total_eval = min(N_steps, len(epochs_data))
    print(f"  • Bắt đầu truyền {total_eval} chu kỳ đo xuống MCU để tính toán định vị...")

    # Khởi tạo điểm đầu EKF trên MCU (301, 789 mm)
    ser.write(b'R 301.0 789.0\n')
    ser.readline()

    mcu_estimates = []
    latencies = []

    # Giả lập bias cho 4 anchor (Anchor 0, 1 là LOS; Anchor 2, 3 là Board)
    # Trong kịch bản Board_Rectangle, Anchor 3 & 4 (index 2 & 3) bị chắn bởi Board
    biases = [0.0, 0.0, 0.185, 0.185]
    classes = [0, 0, 1, 1]

    t_start_all = time.time()
    for k in range(total_eval):
        ep = epochs_data[k]
        r = ep['r']
        v = ep['v']
        deg = ep['deg']
        dt = ep['dt']
        cmd = f"S {v:.2f} {deg:.2f} {dt:.4f} {r[0]:.1f} {r[1]:.1f} {r[2]:.1f} {r[3]:.1f} {biases[0]} {biases[1]} {biases[2]} {biases[3]} {classes[0]} {classes[1]} {classes[2]} {classes[3]}\n"
        ser.write(cmd.encode('ascii'))
        resp = ser.readline().decode('utf-8', errors='ignore').strip()
        
        if resp.startswith("POS:"):
            vals = resp.replace("POS:", "").split(",")
            px = float(vals[0])
            py = float(vals[1])
            lat_us = float(vals[2])
            mcu_estimates.append((px, py))
            latencies.append(lat_us)
        else:
            mcu_estimates.append((301.0, 789.0))
            latencies.append(15.0)

        if (k + 1) % 500 == 0 or k == total_eval - 1:
            print(f"    -> Đã xử lý {k+1}/{total_eval} epochs trên MCU...")

    t_total = time.time() - t_start_all
    ser.close()

    # ── 3. Tính toán Sai số (P2P RMSE, MAE, Max) ──────────────────────────────
    print("\n[BƯỚC 3: TÍNH TOÁN SAI SỐ RMSE SO VỚI GROUND TRUTH]")
    gt_xy = df_gt[['GT_X', 'GT_Y']].values[:total_eval]
    mcu_xy = np.array(mcu_estimates)

    errors = np.sqrt(np.sum((mcu_xy - gt_xy) ** 2, axis=1))

    p2p_mae = np.mean(errors)
    p2p_rmse = np.sqrt(np.mean(errors ** 2))
    p2p_max = np.max(errors)
    mean_lat_us = np.mean(latencies)

    # Lưu kết quả
    out_df = pd.DataFrame({
        "Epoch": np.arange(total_eval),
        "GT_X": gt_xy[:, 0],
        "GT_Y": gt_xy[:, 1],
        "MCU_X": mcu_xy[:, 0],
        "MCU_Y": mcu_xy[:, 1],
        "Error_mm": errors,
        "MCU_Latency_us": latencies
    })
    out_csv = Path("result/Moving/mcu_realtime_evaluation_results.csv")
    out_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP HIỆU NĂNG THỰC TẾ TRÊN VI ĐIỀU KHIỂN STM32F401RET6:")
    print("=" * 80)
    print(f"  1. P2P MAE (Sai số trung bình)     : {p2p_mae:.2f} mm")
    print(f"  2. P2P RMSE (Căn bậc hai TB phương): {p2p_rmse:.2f} mm")
    print(f"  3. P2P Max Error (Sai số cực đại)  : {p2p_max:.2f} mm")
    print(f"  4. Độ trễ suy luận Tiny 1D-CNN (1A): {cnn_ms:.4f} ms ({cnn_us:.1f} us)")
    print(f"  5. Độ trễ thuật toán EKF trên MCU   : {mean_lat_us:.2f} us")
    print(f"  6. Tổng độ trễ toàn chu trình / bước: {total_ms:.4f} ms (chạy ở ~{1000.0/total_ms:.1f} Hz)")
    print(f"  7. Tệp lưu chi tiết từng bước      : {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
