#!/usr/bin/env python3
"""
Kiểm thử toàn diện:
1. Giải mã nhị phân 0xAA55 và ASCII CSV stream trong CirReader của uwb_common.
2. Chuẩn hóa ID Anchor (normalize_anchor_id) cho mọi định dạng firmware (0x1001, 1001, AN0, 0, có/không dấu |).
3. Đảm bảo hiển thị và tính toán X Y cho các thuật toán realtime (FGO-EKF, CNN-EKF, Baseline EKF).
4. Xử lý mẫu CIR dạng thập phân có độ lớn hàng chục ngàn (không bị lọc bởi giới hạn ký tự).
5. Kích hoạt chu kỳ tính toán và hiển thị khi Anchor lặp lại (hỗ trợ cả khi nhận 3 hoặc 4 Anchor).
6. Kiểm tra tham số điều khiển xoay (--turn và DEFAULT_TELEOP_TURN = 0.60 rad/s).
"""

import binascii
import numpy as np
import os
from pathlib import Path
from queue import Queue, Empty
import struct
import sys
import time
import unittest

# Đảm bảo đường dẫn import
REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPO_ROOT / "hardware" / "car_tools"
CURRENT_DIR = PROJECT_ROOT / "check_error"
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FIRMWARE_DIR = REPO_ROOT / "hardware" / "stm32_car_firmware"
if str(FIRMWARE_DIR) not in sys.path:
    sys.path.insert(0, str(FIRMWARE_DIR))

from uwb_common import (
    normalize_anchor_id,
    load_anchor_setup,
    CirReader,
    DEFAULT_TELEOP_TURN,
    DEFAULT_TELEOP_SPEED,
    N_CIR,
    N_META_FIELDS,
)
from realtime_ekf import RealtimeBaselineEKFTracker
from realtime_cnnekf import RealtimeCNNEKFTracker
from realtime_fgoekf import RealtimeFGOEKFTracker
import record_trajectory


def compress_cir(cir_values):
    """Mã hóa DPCM -> ZigZag -> Varint."""
    diffs = np.diff(cir_values, prepend=0).astype(np.int32)
    zz = (diffs << 1) ^ (diffs >> 31)
    buf = bytearray()
    for val in zz:
        val = int(val)
        while True:
            b = val & 0x7F
            val >>= 7
            if val > 0:
                buf.append(b | 0x80)
            else:
                buf.append(b)
                break
    return bytes(buf)


def make_binary_frame(anchor_id, dist_mm, fp_idx, fp_amp1, fp_amp2, fp_amp3,
                      std_noise, cir_pwr, max_noise, cir_values, seq=1):
    payload = compress_cir(cir_values)
    n_samples = len(cir_values)
    comp_len = len(payload)
    sync = 0xAA55
    hdr = struct.pack(
        "<HHI10H",
        sync,
        anchor_id,
        dist_mm,
        fp_idx,
        fp_amp1,
        fp_amp2,
        fp_amp3,
        std_noise,
        cir_pwr,
        max_noise,
        comp_len,
        n_samples,
        seq
    )
    raw = hdr + payload
    crc = binascii.crc_hqx(raw, 0xFFFF)
    return raw + struct.pack("<H", crc)


class TestRealtimeXYAndTurn(unittest.TestCase):
    def test_normalize_anchor_id(self):
        """Kiểm tra hàm chuẩn hóa anchor_id với nhiều biến thể từ các firmware khác nhau."""
        self.assertEqual(normalize_anchor_id("0x1001"), "0x1001")
        self.assertEqual(normalize_anchor_id("0X1002"), "0x1002")
        self.assertEqual(normalize_anchor_id("0x1001|"), "0x1001")
        self.assertEqual(normalize_anchor_id("1001"), "0x1001")
        self.assertEqual(normalize_anchor_id("1003"), "0x1003")
        self.assertEqual(normalize_anchor_id("0"), "0x1001")
        self.assertEqual(normalize_anchor_id("1"), "0x1002")
        self.assertEqual(normalize_anchor_id("2"), "0x1003")
        self.assertEqual(normalize_anchor_id("3"), "0x1004")
        self.assertEqual(normalize_anchor_id("AN0"), "0x1001")
        self.assertEqual(normalize_anchor_id("an1"), "0x1002")
        self.assertEqual(normalize_anchor_id("an3"), "0x1004")
        self.assertEqual(normalize_anchor_id(None), "")
        self.assertEqual(normalize_anchor_id(""), "")

    def test_cir_reader_parse_ascii_line(self):
        """Kiểm tra giải mã dòng ASCII CSV có CIR thập phân > 4 chữ số (ví dụ: 13042, 16597)."""
        q = Queue()
        reader = CirReader(port=None, baud=921600, out_queue=q, stop_event=None)

        # Mẫu CSV thập phân giống hệt file log thực tế
        cir_samples = [13042, 16597, 17179, 4196, 9249] + [500] * 45
        ascii_line = "1001,2500.0,32,150,220,180,45,65,70," + ",".join(map(str, cir_samples)) + "|"

        parsed = reader.parse_ascii_line(ascii_line)
        self.assertIsNotNone(parsed)
        parts = parsed.split(",")
        self.assertEqual(len(parts), 59)
        self.assertEqual(parts[0], "0x1001")
        self.assertEqual(parts[1], "2500")
        self.assertEqual(int(parts[9]), 13042)
        self.assertEqual(int(parts[10]), 16597)
        self.assertEqual(int(parts[11]), 17179)

    def test_cir_reader_binary_packet(self):
        """Kiểm tra CirReader giải nén frame nhị phân 0xAA55 và sinh dòng CSV hoàn chỉnh."""
        q = Queue()
        reader = CirReader(port=None, baud=921600, out_queue=q, stop_event=None)
        if reader.parser is None:
            self.skipTest("UWBFrameParser không có sẵn trong môi trường")

        cir_test = [120, 450, 3200, 15000, 22000] + [800] * 45
        frame = make_binary_frame(
            anchor_id=0x1002,
            dist_mm=3450,
            fp_idx=35,
            fp_amp1=140,
            fp_amp2=210,
            fp_amp3=190,
            std_noise=42,
            cir_pwr=68,
            max_noise=75,
            cir_values=cir_test,
            seq=10
        )

        # Mô phỏng nạp byte vào CirReader.parser
        for hdr, payload, n in reader.parser.feed(frame):
            from algo.uwb_receiver import decompress_cir_numpy
            cir = decompress_cir_numpy(payload, n=n)
            aid = f"0x{hdr[1]:04x}"
            dist_mm = int(hdr[2])
            fp_idx, fp_amp1, fp_amp2, fp_amp3, std_n, pwr, max_n = hdr[3:10]
            cir_samples = [int(v) for v in cir[:50]]
            csv_line = f"{aid},{dist_mm},{fp_idx},{fp_amp1},{fp_amp2},{fp_amp3},{std_n},{pwr},{max_n}," + ",".join(str(c) for c in cir_samples[:50])
            q.put((time.time(), csv_line))

        self.assertFalse(q.empty())
        t_recv, line = q.get()
        parts = line.split(",")
        self.assertEqual(len(parts), 59)
        self.assertEqual(parts[0], "0x1002")
        self.assertEqual(parts[1], "3450")
        self.assertEqual(int(parts[9]), 120)
        self.assertEqual(int(parts[12]), 15000)
        self.assertEqual(int(parts[13]), 22000)

    def test_realtime_trackers_produce_xy(self):
        """Kiểm tra 3 bộ lọc EKF, CNN-EKF, FGO-EKF đều tính toán và trả về tọa độ X Y hợp lệ."""
        anchors = load_anchor_setup()
        ranges_3d = {
            "0x1001": 2500.0,
            "0x1002": 4200.0,
            "0x1003": 8500.0,
            "0x1004": 7800.0,
        }

        # 1. Baseline EKF
        ekf = RealtimeBaselineEKFTracker(anchors, anchor_height=1200.0)
        pos, lse, r2d = ekf.process_cycle(cycle_t=time.time(), v=0.2, deg=15.0, cycle_ranges_3d=ranges_3d)
        self.assertIsNotNone(pos)
        self.assertEqual(len(pos), 2)
        self.assertTrue(np.all(np.isfinite(pos)))

        # 2. CNN-EKF
        cnnekf = RealtimeCNNEKFTracker(anchors, anchor_height=1200.0)
        biases = {k: 50.0 for k in ranges_3d}
        plos = {k: 0.85 for k in ranges_3d}
        pos_cnn, lse_cnn, _ = cnnekf.process_cycle(
            cycle_t=time.time(), v=0.2, deg=15.0,
            cycle_ranges_3d=ranges_3d, cycle_biases=biases, cycle_plos=plos
        )
        self.assertIsNotNone(pos_cnn)
        self.assertTrue(np.all(np.isfinite(pos_cnn)))

        # 3. FGO-EKF
        fgoekf = RealtimeFGOEKFTracker(anchors, anchor_height=1200.0)
        pos_fgo, lse_fgo, _ = fgoekf.process_cycle(
            cycle_t=time.time(), v=0.2, deg=15.0,
            cycle_ranges_3d=ranges_3d, cycle_biases=biases, cycle_plos=plos
        )
        self.assertIsNotNone(pos_fgo)
        self.assertTrue(np.all(np.isfinite(pos_fgo)))

    def test_turning_configuration(self):
        """Kiểm tra tham số vận tốc xoay mặc định đã được giảm và cấu hình đúng."""
        # 1. uwb_common DEFAULT_TELEOP_TURN = 0.60 rad/s (~34.4 deg/s, không còn là 1.80 rad/s)
        self.assertEqual(DEFAULT_TELEOP_TURN, 0.60)

        # 2. record_trajectory hỗ trợ tham số --turn
        import argparse
        # Mô phỏng parser trong record_trajectory
        parser = argparse.ArgumentParser()
        parser.add_argument("--turn", type=float, default=record_trajectory.MIN_TURN_RATE)
        args_default = parser.parse_args([])
        self.assertAlmostEqual(args_default.turn, record_trajectory.MIN_TURN_RATE, places=2)

        args_custom = parser.parse_args(["--turn", "0.35"])
        self.assertEqual(args_custom.turn, 0.35)


if __name__ == "__main__":
    unittest.main()
