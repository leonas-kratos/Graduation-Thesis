#!/usr/bin/env python3
"""
plot_cir_realtime.py
====================
Đọc dữ liệu CIR thời gian thực từ cổng Serial (/dev/ttyACM0, baud 921600).
- Bỏ qua các đặc trưng 7-8D ở giữa (range, fp_index, noise, power,...).
- Trích xuất 50 giá trị CIR raw cuối cùng của từng anchor.
- In 50 giá trị CIR ra console.
- Vẽ đồ thị thời gian thực gồm 4 subplot (lưới 2x2) tương ứng với 4 anchor.
"""

import argparse
import sys
import threading
import time
import matplotlib.pyplot as plt
import numpy as np
import serial

N_CIR = 1016
DEFAULT_ANCHORS = ["0x1001", "0x1002", "0x1003", "0x1004"]
COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

# Bộ đệm dữ liệu chia sẻ giữa luồng đọc Serial và luồng giao diện Matplotlib
data_lock = threading.Lock()
anchor_cir_data = {aid: np.zeros(N_CIR, dtype=np.float32) for aid in DEFAULT_ANCHORS}
anchor_updated = {aid: False for aid in DEFAULT_ANCHORS}
running = True


def serial_reader_thread(port: str, baudrate: int):
    """
    Luồng đọc serial liên tục ở tốc độ cao (921600 baud).
    Giúp Matplotlib không bị giật lag và không bị nghẽn buffer serial.
    """
    global running

    print(f"[*] Đang kết nối tới cổng {port} với baudrate {baudrate}...")
    try:
        ser = serial.Serial(port=port, baudrate=baudrate, timeout=1.0)
        time.sleep(0.5)
        ser.reset_input_buffer()
        print(f"[+] Kết nối thành công tới {port}!")
    except Exception as e:
        print(f"[-] Không thể mở cổng {port}: {e}")
        running = False
        return

    while running:
        try:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            # Làm sạch ký tự kết thúc như '|' hoặc khoảng trắng
            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]

            # Cần ít nhất anchor_id + 50 giá trị CIR
            if len(parts) < N_CIR + 1:
                continue

            anchor_id = parts[0].strip().lower()

            # Trích xuất 1016 giá trị CIR raw cuối cùng (hỗ trợ HEX text)
            try:
                cir_values = [int(x, 16) for x in parts[-N_CIR:]]
            except ValueError:
                # Dòng bị lỗi định dạng / ký tự lạ
                continue

            # In thông tin ra console
            print(f"\n[Anchor {anchor_id}] Đã nhận {N_CIR} mẫu CIR (Peak: {max(cir_values)}):")
            print(np.array(cir_values, dtype=np.int32))

            # Cập nhật vào dictionary dùng chung cho GUI
            with data_lock:
                # Nếu anchor_id chưa có trong danh sách 4 anchor mặc định, tự động gán vào slot trống
                if anchor_id not in anchor_cir_data:
                    for key in list(anchor_cir_data.keys()):
                        if not anchor_updated[key]:
                            anchor_cir_data[anchor_id] = anchor_cir_data.pop(key)
                            anchor_updated[anchor_id] = False
                            del anchor_updated[key]
                            break

                if anchor_id in anchor_cir_data:
                    anchor_cir_data[anchor_id] = np.array(cir_values, dtype=np.float32)
                    anchor_updated[anchor_id] = True

        except Exception as e:
            if running:
                print(f"[!] Lỗi đọc serial: {e}")
            break

    try:
        ser.close()
    except Exception:
        pass
    print("[*] Luồng serial đã dừng.")


def main():
    parser = argparse.ArgumentParser(description="Đọc 50 CIR raw từ cổng serial và vẽ 4 subplot.")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="Tên cổng serial (mặc định: /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=921600, help="Baudrate (mặc định: 921600)")
    args = parser.parse_args()

    # Khởi chạy luồng đọc dữ liệu từ serial
    reader = threading.Thread(target=serial_reader_thread, args=(args.port, args.baud), daemon=True)
    reader.start()

    # Thiết lập giao diện Matplotlib
    plt.ion()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.canvas.manager.set_window_title(f"Real-Time CIR Monitor - {args.port} @ {args.baud}")
    axes = axes.flatten()

    lines = []
    x = np.arange(N_CIR)

    # Khởi tạo 4 đường vẽ cho 4 subplots
    for i, ax in enumerate(axes):
        line, = ax.plot(x, np.zeros(N_CIR), color=COLORS[i % len(COLORS)], lw=1.8, marker=".", markersize=4)
        lines.append(line)
        ax.set_xlim(0, N_CIR - 1)
        ax.set_ylim(0, 30000)
        ax.set_xlabel(f"Chỉ số CIR (0 - {N_CIR - 1})")
        ax.set_ylabel("Biên độ (Magnitude)")
        ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(pad=2.5)

    global running
    try:
        while running and plt.fignum_exists(fig.number):
            with data_lock:
                current_anchors = list(anchor_cir_data.keys())
                for i in range(min(4, len(current_anchors))):
                    aid = current_anchors[i]
                    y = anchor_cir_data[aid]
                    lines[i].set_ydata(y)

                    # Tự động co giãn trục Y linh hoạt theo biên độ sóng
                    max_val = np.max(y) if len(y) > 0 else 0
                    if max_val > 500:
                        axes[i].set_ylim(0, max(30000, max_val * 1.15))

                    status = "ONLINE" if anchor_updated.get(aid, False) else "WAITING..."
                    axes[i].set_title(f"Anchor {aid} ({status}) | Max CIR: {int(max_val)}", fontsize=11, fontweight="bold")

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.04)  # ~25 FPS mượt mà
    except KeyboardInterrupt:
        print("\n[*] Đang tắt chương trình...")
    finally:
        running = False
        plt.close("all")
        print("[+] Hoàn tất.")


if __name__ == "__main__":
    main()
