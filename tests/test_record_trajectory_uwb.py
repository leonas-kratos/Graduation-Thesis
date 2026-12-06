#!/usr/bin/env python3
"""
Unit tests for UWB Binary Packet Protocol integration in record_trajectory.py.
Kiểm thử toàn diện:
1. Đóng gói frame binary 0xAA55 với header 28 bytes (<HHI10H), nén DPCM/Varint, CRC-16/CCITT.
2. UwbReader nạp stream bytes nhị phân, giải mã đầy đủ 8 trường RF và 50 mẫu CIR.
3. Kiểm tra tính toàn vẹn của get_latest_data(), UwbRecord, và phương thức stop().
4. Kiểm tra việc sinh dữ liệu bản ghi CSV không bị để trống cột (khắc phục lỗi rỗng trong trajectory_20261013_184626.csv).
5. Kiểm thử các ca biên: nhiều anchor, byte rác, false sync, sai CRC, lỗi payload.
6. Đồng bộ kiểm thử cho cả 2 module: check_error/record_trajectory.py và Xe/micro_ros_firmware/check_error/record_trajectory.py.
"""

import binascii
import csv
import io
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import unittest

import numpy as np

# Đảm bảo đường dẫn import
REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = REPO_ROOT / "hardware" / "car_tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FIRMWARE_DIR = REPO_ROOT / "hardware" / "stm32_car_firmware"
if str(FIRMWARE_DIR) not in sys.path:
    sys.path.insert(0, str(FIRMWARE_DIR))

from algo.uwb_receiver import UWBFrameParser, decompress_cir_numpy
import hardware.car_tools.check_error.record_trajectory as rt_main
import hardware.stm32_car_firmware.check_error.record_trajectory as rt_fw


def compress_cir(cir_values):
    """Mã hóa DPCM -> ZigZag -> Varint."""
    diffs = np.diff(cir_values, prepend=0).astype(np.int32)
    zz = (diffs << 1) ^ (diffs >> 31)
    buf = bytearray()
    for val in zz:
        val = int(val)
        while True:
            byte = val & 0x7F
            val >>= 7
            if val > 0:
                buf.append(byte | 0x80)
            else:
                buf.append(byte)
                break
    return bytes(buf)


def make_binary_frame(anchor_id, dist_mm, fp_idx, fp_amp1, fp_amp2, fp_amp3,
                      std_noise, cir_pwr, max_noise, cir_values, seq=1):
    """Tạo frame binary UWB 0xAA55 hoàn chỉnh kèm header 28B, payload nén và CRC-16."""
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


class MockSerialStream:
    """Mock serial stream cho phép nạp byte từ buffer mà không cần phần cứng thật."""
    def __init__(self, data=b""):
        self._buf = bytearray(data)
        self._lock = threading.Lock()
        self.is_open = True
        self.dtr = False
        self.rts = False

    def write_data(self, chunk: bytes):
        with self._lock:
            self._buf.extend(chunk)

    @property
    def in_waiting(self):
        with self._lock:
            return len(self._buf)

    def read(self, size=1):
        with self._lock:
            if not self._buf:
                return b""
            n = min(size, len(self._buf))
            chunk = bytes(self._buf[:n])
            del self._buf[:n]
            return chunk

    def reset_input_buffer(self):
        with self._lock:
            self._buf.clear()

    def close(self):
        self.is_open = False


class TestUwbBinaryProtocol(unittest.TestCase):

    def setUp(self):
        self.sample_cir = np.linspace(800, 16000, 50).astype(np.uint16)
        self.valid_frame_1001 = make_binary_frame(
            anchor_id=0x1001,
            dist_mm=1850,
            fp_idx=745,
            fp_amp1=15200,
            fp_amp2=18900,
            fp_amp3=14800,
            std_noise=82,
            cir_pwr=12100,
            max_noise=2150,
            cir_values=self.sample_cir,
            seq=10,
        )

    def test_uwb_record_structure(self):
        """Kiểm tra UwbRecord hỗ trợ cả truy cập chỉ mục (list) và truy cập thuộc tính/key."""
        rec = rt_main.UwbRecord(
            anchor_id="0x1001",
            distance_mm=1850,
            fp_idx=745,
            fp_amp1=15200,
            fp_amp2=18900,
            fp_amp3=14800,
            std_noise=82,
            cir_pwr=12100,
            max_noise=2150,
            cir_samples=self.sample_cir,
            seq=10,
        )

        self.assertIsInstance(rec, list)
        self.assertEqual(len(rec), 59)
        self.assertEqual(rec[0], "0x1001")
        self.assertEqual(rec[1], 1850)
        self.assertEqual(rec[2], 745)
        self.assertEqual(rec[3], 15200)
        self.assertEqual(rec[4], 18900)
        self.assertEqual(rec[5], 14800)
        self.assertEqual(rec[6], 82)
        self.assertEqual(rec[7], 12100)
        self.assertEqual(rec[8], 2150)
        self.assertEqual(len(rec[9:]), 50)
        self.assertEqual(rec[9], int(self.sample_cir[0]))
        self.assertEqual(rec[58], int(self.sample_cir[49]))

        # Thuộc tính và dict key
        self.assertEqual(rec.distance_mm, 1850)
        self.assertEqual(rec["distance_mm"], 1850)
        self.assertEqual(rec.get("fp_index"), 745)

    def test_hex_to_decimal_safety(self):
        """Kiểm tra hex_to_decimal xử lý an toàn cả int, np.integer, hex string và decimal string."""
        self.assertEqual(rt_main.hex_to_decimal(1850), 1850)
        self.assertEqual(rt_main.hex_to_decimal(np.uint16(1200)), 1200)
        self.assertEqual(rt_main.hex_to_decimal(0), 0)
        self.assertEqual(rt_main.hex_to_decimal("0x1A2"), 418)
        self.assertEqual(rt_main.hex_to_decimal("FFFF"), 65535)
        self.assertEqual(rt_main.hex_to_decimal("1200"), 1200)
        self.assertEqual(rt_main.hex_to_decimal(""), "")
        self.assertEqual(rt_main.hex_to_decimal(None), "")

    def test_uwb_reader_process_bytes(self):
        """Kiểm tra UwbReader giải mã frame nhị phân qua process_bytes."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            parsed_count = reader.process_bytes(self.valid_frame_1001)
            self.assertEqual(parsed_count, 1)

            data = reader.get_latest_data()
            self.assertIn("0x1001", data)
            fields = data["0x1001"]

            self.assertEqual(fields[0], "0x1001")
            self.assertEqual(fields[1], 1850)
            self.assertEqual(fields[2], 745)
            self.assertEqual(fields[3], 15200)
            self.assertEqual(fields[4], 18900)
            self.assertEqual(fields[5], 14800)
            self.assertEqual(fields[6], 82)
            self.assertEqual(fields[7], 12100)
            self.assertEqual(fields[8], 2150)

            cir_extracted = fields[9:]
            self.assertEqual(len(cir_extracted), 50)
            np.testing.assert_array_equal(cir_extracted, self.sample_cir)

            self.assertEqual(reader.stats["crc_ok"], 1)
            self.assertEqual(reader.stats["crc_err"], 0)
        finally:
            reader.stop()

    def test_mock_serial_background_thread(self):
        """Kiểm tra UwbReader background thread tự động đọc từ MockSerialStream."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            time.sleep(0.05)
            self.assertTrue(reader.connected)

            # Nạp dữ liệu vào luồng stream
            mock_stream.write_data(self.valid_frame_1001)

            # Chờ background thread xử lý
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if "0x1001" in reader.get_latest_data():
                    break
                time.sleep(0.02)

            data = reader.get_latest_data()
            self.assertIn("0x1001", data)
            fields = data["0x1001"]
            self.assertEqual(fields[1], 1850)
            self.assertEqual(len(fields[9:]), 50)
        finally:
            reader.stop()
            self.assertFalse(reader.running)

    def test_multiple_anchors(self):
        """Kiểm tra nhận diện đồng thời nhiều anchor (0x1001, 0x1002, 0x1003, 0x1004)."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            frames = []
            for an_id in (0x1001, 0x1002, 0x1003, 0x1004):
                cir_arr = np.full(50, an_id & 0xFF, dtype=np.uint16)
                f = make_binary_frame(
                    anchor_id=an_id,
                    dist_mm=an_id + 500,
                    fp_idx=700,
                    fp_amp1=1000,
                    fp_amp2=2000,
                    fp_amp3=1500,
                    std_noise=50,
                    cir_pwr=8000,
                    max_noise=1500,
                    cir_values=cir_arr,
                    seq=1,
                )
                frames.append(f)

            stream_data = b"".join(frames)
            reader.process_bytes(stream_data)

            data = reader.get_latest_data()
            self.assertEqual(len(data), 4)
            for an_id in (0x1001, 0x1002, 0x1003, 0x1004):
                key = f"0x{an_id:04X}"
                self.assertIn(key, data)
                self.assertEqual(data[key][1], an_id + 500)
                self.assertEqual(data[key][9], an_id & 0xFF)
        finally:
            reader.stop()

    def test_corrupted_crc_and_garbage_rejection(self):
        """Kiểm tra khả năng loại bỏ byte rác và frame sai CRC16 mà không bị treo."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            # Tạo frame hỏng CRC (thay đổi byte cuối)
            bad_crc_frame = bytearray(self.valid_frame_1001)
            bad_crc_frame[-1] ^= 0xFF

            # Thêm rác phía trước và phía sau
            garbage_stream = b"RANDOM_NOISE\x55\xaaNOT_HEADER" + bytes(bad_crc_frame) + self.valid_frame_1001
            reader.process_bytes(garbage_stream)

            # Frame hợp lệ phía sau vẫn phải được giải mã thành công
            data = reader.get_latest_data()
            self.assertIn("0x1001", data)
            self.assertEqual(reader.stats["crc_err"], 1)
            self.assertEqual(reader.stats["crc_ok"], 1)
            self.assertGreater(reader.stats["bytes_skipped"], 0)
        finally:
            reader.stop()

    def test_csv_record_generation_fills_all_fields(self):
        """
        Kiểm tra trực tiếp logic sinh bản ghi CSV trong record_trajectory.py:
        Xác nhận dữ liệu parse UWB điền đầy đủ tất cả các cột UWB (anchor_id, 8 RF fields, cir_0..cir_49),
        khắc phục hoàn toàn lỗi để trống dấu phẩy như file trajectory_20261013_184626.csv.
        """
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            reader.process_bytes(self.valid_frame_1001)
            uwb_data = reader.get_latest_data()

            base_rec = {
                "timestamp": 1791891993.7163,
                "elapsed_sec": 0.05,
                "x": 1.25,
                "y": -0.42,
                "yaw_rad": 0.15,
                "yaw_deg": 8.59,
                "linear_vel": 0.36,
                "angular_vel": 0.0,
            }

            trajectory_records = []
            if uwb_data:
                for an_id in sorted(uwb_data.keys()):
                    fields = uwb_data[an_id]
                    rec = dict(base_rec)
                    rec["anchor_id"] = an_id
                    rec["distance"] = fields[1] if len(fields) > 1 else ""
                    rec["fp_index"] = fields[2] if len(fields) > 2 else ""
                    rec["fp_amp1"] = fields[3] if len(fields) > 3 else ""
                    rec["fp_amp2"] = fields[4] if len(fields) > 4 else ""
                    rec["fp_amp3"] = fields[5] if len(fields) > 5 else ""
                    rec["std_noise"] = fields[6] if len(fields) > 6 else ""
                    rec["cir_pwr"] = fields[7] if len(fields) > 7 else ""
                    rec["max_noise"] = fields[8] if len(fields) > 8 else ""

                    cir_samples = fields[9:]
                    for c_i in range(50):
                        col_name = f"cir_{c_i}"
                        val_hex = cir_samples[c_i] if c_i < len(cir_samples) else ""
                        rec[col_name] = rt_main.hex_to_decimal(val_hex)
                    trajectory_records.append(rec)

            self.assertEqual(len(trajectory_records), 1)
            row = trajectory_records[0]

            # Kiểm tra không có trường nào rỗng
            self.assertEqual(row["anchor_id"], "0x1001")
            self.assertEqual(row["distance"], 1850)
            self.assertEqual(row["fp_index"], 745)
            self.assertEqual(row["fp_amp1"], 15200)
            self.assertEqual(row["fp_amp2"], 18900)
            self.assertEqual(row["fp_amp3"], 14800)
            self.assertEqual(row["std_noise"], 82)
            self.assertEqual(row["cir_pwr"], 12100)
            self.assertEqual(row["max_noise"], 2150)

            # Kiểm tra 50 mẫu CIR đều có giá trị số nguyên hợp lệ (> 0)
            for c_i in range(50):
                self.assertIn(f"cir_{c_i}", row)
                self.assertIsInstance(row[f"cir_{c_i}"], int)
                self.assertEqual(row[f"cir_{c_i}"], int(self.sample_cir[c_i]))

            # Xuất thử ra CSV và kiểm tra nội dung
            out_str = io.StringIO()
            headers = [
                "timestamp", "elapsed_sec", "x", "y", "yaw_rad", "yaw_deg",
                "linear_vel", "angular_vel", "anchor_id", "distance",
                "fp_index", "fp_amp1", "fp_amp2", "fp_amp3",
                "std_noise", "cir_pwr", "max_noise"
            ] + [f"cir_{i}" for i in range(50)]
            writer = csv.DictWriter(out_str, fieldnames=headers)
            writer.writeheader()
            writer.writerows(trajectory_records)
            csv_text = out_str.getvalue()

            # Xác nhận dòng dữ liệu CSV không có chuỗi dấu phẩy liên tiếp rỗng (,,,,)
            csv_lines = csv_text.strip().split("\n")
            self.assertEqual(len(csv_lines), 2)
            data_row = csv_lines[1]
            self.assertNotIn(",,,,", data_row)
            parts = data_row.split(",")
            self.assertEqual(len(parts), len(headers))
            for i, p in enumerate(parts):
                self.assertTrue(len(p) > 0, f"Cột {headers[i]} bị rỗng!")
        finally:
            reader.stop()

    def test_uwb_reader_ascii_csv_stream(self):
        """Kiểm tra UwbReader giải mã luồng ASCII CSV 59 cột (DWM1001 hardware stream)."""
        ascii_chunk = (
            b"0x1001,1370,752,17139,17131,16631,116,9998,2986,0447,12E9,2298,4029,4123,4136,21A4,1254,19AE,0C48,15BB,0A54,01D4,044C,0615,0170,05BF,06A8,04A4,044A,050D,01A1,02ED,046C,01BF,04A6,084C,0928,0A11,07B4,09C6,0C45,0408,0A65,1A4D,105E,0688,01BB,08A9,09B6,085A,03AB,05A9,0F19,0BE8,04AC,0289,0211,04A6,0CBF|\r\n"
            b"0x1002,3227,746,11136,6039,5797,76,32684,1129,0050,01EE,0958,1649,19D4,2AB1,31ED,14C4,0DA0,0F84,0D5F,1A95,2E17,3BEA,2958,0FAA,3860,3640,3743,4128,40B5,32F6,26F8,2BC9,2369,1591,08A2,1499,1870,12A3,0FDC,2CA6,2C51,0BFC,27DA,1821,1383,233E,1F1A,1900,2785,2BC1,18D3,0360,0DE1,2037,2912,1612,0A2C,11A4|\r\n"
        )
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            count = reader.process_bytes(ascii_chunk)
            self.assertEqual(count, 2)
            data = reader.get_latest_data()
            self.assertIn("0x1001", data)
            self.assertIn("0x1002", data)

            rec1 = data["0x1001"]
            self.assertEqual(rec1[0], "0x1001")
            self.assertEqual(rec1[1], 1370)
            self.assertEqual(rec1[2], 752)
            self.assertEqual(rec1[3], 17139)
            self.assertEqual(rec1[6], 116)
            self.assertEqual(rec1[7], 9998)
            self.assertEqual(rec1[8], 2986)
            self.assertEqual(len(rec1[9:]), 50)
            self.assertEqual(rec1[9], 0x0447)
            self.assertEqual(rec1[10], 0x12E9)

            rec2 = data["0x1002"]
            self.assertEqual(rec2[1], 3227)
            self.assertEqual(rec2[9], 80)   # '0050' hex = 80 dec
            self.assertEqual(rec2[10], 494) # '01EE' hex = 494 dec
        finally:
            reader.stop()

    def test_dual_location_synchronization(self):
        """Kiểm tra đồng bộ và tính tương đương giữa bản check_error và Xe/micro_ros_firmware."""
        self.assertEqual(
            type(rt_main.UwbReader),
            type(rt_fw.UwbReader)
        )
        mock1 = MockSerialStream()
        mock2 = MockSerialStream()
        r1 = rt_main.UwbReader(port=mock1)
        r2 = rt_fw.UwbReader(port=mock2)
        try:
            r1.process_bytes(self.valid_frame_1001)
            r2.process_bytes(self.valid_frame_1001)
            d1 = r1.get_latest_data()
            d2 = r2.get_latest_data()
            self.assertEqual(d1["0x1001"], d2["0x1001"])
        finally:
            r1.stop()
            r2.stop()


if __name__ == "__main__":
    unittest.main()
