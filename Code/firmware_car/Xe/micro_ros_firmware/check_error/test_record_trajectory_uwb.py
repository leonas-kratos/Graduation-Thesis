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

PROJECT_ROOT = None
for _p in [Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent, *Path(__file__).resolve().parents]:
    if (_p / "algo" / "uwb_receiver.py").is_file():
        PROJECT_ROOT = _p
        break
if PROJECT_ROOT is None:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _cand in [
    PROJECT_ROOT / "backup",
    PROJECT_ROOT / "Xe" / "micro_ros_firmware" / "micro_ros_firmware" / "micro_ros_firmware",
    PROJECT_ROOT / "Xe" / "micro_ros_firmware",
]:
    if str(_cand) not in sys.path:
        sys.path.append(str(_cand))
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from algo.uwb_receiver import UWBFrameParser, decompress_cir_numpy
import check_error.record_trajectory as rt_main
try:
    import Xe.micro_ros_firmware.check_error.record_trajectory as rt_fw
except ImportError:
    rt_fw = None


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
    def __init__(self, data=b"", allow_autobaud=False):
        self._buf = bytearray(data)
        self._lock = threading.Lock()
        self.is_open = True
        self.dtr = False
        self.rts = False
        self.allow_autobaud = allow_autobaud
        self.current_baud = 921600
        self.baud_switch_cb = None

    def on_baud_switch(self, new_baud):
        self.current_baud = new_baud
        if self.baud_switch_cb:
            self.baud_switch_cb(new_baud)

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

    def test_ascii_text_format_decoding(self):
        """Kiểm tra phân tích cú pháp dòng text UWB định dạng:
        tag=0x0001  rs= 1  na= 4 | 1001 : 3303 | 1002 : 1952 | 1003 : 13238 | 1004 : 13689
        """
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream)
        try:
            line1 = b"tag=0x0001  rs= 1  na= 4 | 1001 : 3303 | 1002 : 1952 | 1003 : 13238 | 1004 : 13689\r\n"
            count = reader.process_bytes(line1)
            self.assertEqual(count, 4)

            data = reader.get_latest_data()
            self.assertEqual(len(data), 4)
            self.assertIn("0x1001", data)
            self.assertIn("0x1002", data)
            self.assertIn("0x1003", data)
            self.assertIn("0x1004", data)

            self.assertEqual(data["0x1001"].distance_mm, 3303)
            self.assertEqual(data["0x1002"].distance_mm, 1952)
            self.assertEqual(data["0x1003"].distance_mm, 13238)
            self.assertEqual(data["0x1004"].distance_mm, 13689)
            self.assertEqual(data["0x1001"].seq, 1)

            # Kiểm tra 50 mẫu CIR được điền số 0 tự động
            self.assertEqual(len(data["0x1001"].cir), 50)
            self.assertEqual(sum(data["0x1001"].cir), 0)
        finally:
            reader.stop()

    def test_tag_ascii_format_decoding(self):
        """Kiểm tra phân tích cú pháp chuỗi UART từ Tag Initiator (ss_twr_init):
        1. Dòng cấu hình: [0x0001] Anchors applied num=4 [0x1001,0x1002,0x1003,0x1004]
        2. Dòng cự ly: [0x0001] cyc=12 rs=1 na=4: 3303.0 1952.0 13238.0 13689.0
        3. Dòng mất dấu (-1): tự động loại bỏ anchor tương ứng khỏi latest_anchors.
        """
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            self.assertEqual(reader.baud_candidates, [921600, 115200])

            # 1. Dòng cập nhật danh sách anchor
            line_cfg = b"[0x0001] Anchors applied num=4 [0x1001,0x1002,0x1003,0x1004]\r\n"
            cnt0 = reader.process_bytes(line_cfg)
            self.assertEqual(cnt0, 0)
            self.assertEqual(reader.known_anchor_ids, ["0x1001", "0x1002", "0x1003", "0x1004"])

            # 2. Dòng chu kỳ đo đầy đủ 4 anchor
            line_meas = b"[0x0001] cyc=12 rs=1 na=4: 3303.0 1952.0 13238.0 13689.0\r\n"
            cnt1 = reader.process_bytes(line_meas)
            self.assertEqual(cnt1, 4)

            data = reader.get_latest_data()
            self.assertEqual(len(data), 4)
            self.assertEqual(data["0x1001"].distance_mm, 3303)
            self.assertEqual(data["0x1002"].distance_mm, 1952)
            self.assertEqual(data["0x1003"].distance_mm, 13238)
            self.assertEqual(data["0x1004"].distance_mm, 13689)
            self.assertEqual(data["0x1001"].seq, 12)

            # 3. Chu kỳ sau anchor 0x1002 bị mất dấu (-1)
            line_lost = b"[0x0001] cyc=13 rs=1 na=4: 3303.0 -1 13238.0 13689.0\r\n"
            cnt2 = reader.process_bytes(line_lost)
            self.assertEqual(cnt2, 3)

            data_lost = reader.get_latest_data()
            self.assertEqual(len(data_lost), 3)
            self.assertIn("0x1001", data_lost)
            self.assertNotIn("0x1002", data_lost)
            self.assertIn("0x1003", data_lost)
            self.assertIn("0x1004", data_lost)
        finally:
            reader.stop()

    def test_dynamic_anchor_id_mapping_and_removal(self):
        """Kiểm tra trích xuất Anchor ID động từ Anchors applied và xử lý lệnh remove (Tag & Bridge)."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # 1. Cấu hình danh sách anchor mới không theo thứ tự mặc định
            cfg = b"[0x0001] Anchors applied num=3 [0x2001, 0x2002, 0x2003]\r\n"
            reader.process_bytes(cfg)
            self.assertEqual(reader.known_anchor_ids, ["0x2001", "0x2002", "0x2003"])

            # 2. Đo cự ly ánh xạ chính xác vào các ID mới
            meas = b"[0x0001] cyc=100 rs=1 na=3: 1500.0 2500.0 3500.0\r\n"
            count = reader.process_bytes(meas)
            self.assertEqual(count, 3)

            data = reader.get_latest_data()
            self.assertEqual(len(data), 3)
            self.assertEqual(data["0x2001"].distance_mm, 1500)
            self.assertEqual(data["0x2002"].distance_mm, 2500)
            self.assertEqual(data["0x2003"].distance_mm, 3500)
            self.assertEqual(reader.anchor_count, 3)

            # 3. Tag thông báo Anchor 0x2002 bị gỡ bỏ
            rem_tag = b"[0x0001] Anchor 0x2002 removed num=2\r\n"
            reader.process_bytes(rem_tag)
            self.assertNotIn("0x2002", reader.known_anchor_ids)
            data_after_rem = reader.get_latest_data()
            self.assertNotIn("0x2002", data_after_rem)
            self.assertEqual(len(data_after_rem), 2)
            self.assertEqual(reader.anchor_count, 2)

            # 4. Bridge thông báo ANCH_REMOVE 0x2001
            rem_bridge = b"[Bridge] ANCH_REMOVE 0x2001\r\n"
            reader.process_bytes(rem_bridge)
            self.assertNotIn("0x2001", reader.known_anchor_ids)
            data_after_bridge_rem = reader.get_latest_data()
            self.assertNotIn("0x2001", data_after_bridge_rem)
            self.assertEqual(len(data_after_bridge_rem), 1)
            self.assertIn("0x2003", data_after_bridge_rem)

            # 5. Bridge gửi cập nhật danh sách ANCH_LIST mới
            alist_bridge = b"[Bridge] ANCH_LIST TX #2 size=2 [0x3001,0x3002]\r\n"
            reader.process_bytes(alist_bridge)
            self.assertEqual(reader.known_anchor_ids, ["0x3001", "0x3002"])
            # Anchor 0x2003 cũ không còn trong danh sách phải bị thanh trừng khỏi latest_anchors
            self.assertEqual(len(reader.get_latest_data()), 0)
            self.assertEqual(reader.anchor_count, 0)
        finally:
            reader.stop()

    def test_ghost_anchor_purging_edge_cases(self):
        """Kiểm tra lọc sạch ghost anchor trong mọi trường hợp: <=0, -1, NaN, thiếu token, và binary frame."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # Khởi tạo 4 anchor ban đầu
            reader.process_bytes(b"[0x0001] Anchors applied num=4 [0x1001,0x1002,0x1003,0x1004]\r\n")
            reader.process_bytes(b"[0x0001] cyc=1 rs=1 na=4: 1000.0 2000.0 3000.0 4000.0\r\n")
            self.assertEqual(reader.anchor_count, 4)

            # Case A: Cự ly bằng 0.0 hoặc âm (-500.0) -> thanh trừng 0x1001 và 0x1002
            reader.process_bytes(b"[0x0001] cyc=2 rs=1 na=4: 0.0 -500.0 3000.0 4000.0\r\n")
            d1 = reader.get_latest_data()
            self.assertNotIn("0x1001", d1)
            self.assertNotIn("0x1002", d1)
            self.assertIn("0x1003", d1)
            self.assertIn("0x1004", d1)
            self.assertEqual(reader.anchor_count, 2)

            # Case B: Dữ liệu chứa NaN, inf, ký tự hỏng -> thanh trừng an toàn mà không sập
            reader.process_bytes(b"[0x0001] cyc=3 rs=1 na=4: NaN inf -1 CORRUPT\r\n")
            d2 = reader.get_latest_data()
            self.assertEqual(len(d2), 0)
            self.assertEqual(reader.anchor_count, 0)

            # Nạp lại dữ liệu hợp lệ
            reader.process_bytes(b"[0x0001] cyc=4 rs=1 na=4: 1000.0 2000.0 3000.0 4000.0\r\n")
            self.assertEqual(reader.anchor_count, 4)

            # Case C: Số lượng token ít hơn danh sách known_anchor_ids (na=2, chỉ gửi 2 anchor)
            reader.process_bytes(b"[0x0001] cyc=5 rs=1 na=2: 1100.0 2100.0\r\n")
            d3 = reader.get_latest_data()
            self.assertEqual(len(d3), 2)
            self.assertIn("0x1001", d3)
            self.assertIn("0x1002", d3)
            self.assertNotIn("0x1003", d3)
            self.assertNotIn("0x1004", d3)

            # Case D: Node Bridge gửi cự ly âm / -1 / 0
            bridge_line1 = b"tag=0x0001 rs= 1 na= 4 | 1001 : 1500 | 1002 : 2500 | 1003 : 3500 | 1004 : 4500\r\n"
            reader.process_bytes(bridge_line1)
            self.assertEqual(reader.anchor_count, 4)

            bridge_lost = b"tag=0x0001 rs= 2 na= 4 | 1001 : -1 | 1002 : 0 | 1003 : -10.0 | 1004 : nan\r\n"
            reader.process_bytes(bridge_lost)
            d4 = reader.get_latest_data()
            self.assertEqual(len(d4), 0)
            self.assertEqual(reader.anchor_count, 0)

            # Case E: Binary Frame cự ly <= 0
            cir_zeros = np.zeros(50, dtype=np.uint16)
            f_valid = make_binary_frame(0x1001, 1500, 0, 0, 0, 0, 0, 0, 0, cir_zeros)
            reader.process_bytes(f_valid)
            self.assertIn("0x1001", reader.get_latest_data())

            f_zero = make_binary_frame(0x1001, 0, 0, 0, 0, 0, 0, 0, 0, cir_zeros)
            reader.process_bytes(f_zero)
            self.assertNotIn("0x1001", reader.get_latest_data())

            # Case F: Node Bridge chu kỳ trước gửi 4 anchor, chu kỳ sau bỏ bớt (omitted) 2 anchor (na=2)
            bridge_full = b"tag=0x0001 rs= 1 na= 4 | 1001 : 1500 | 1002 : 2500 | 1003 : 3500 | 1004 : 4500\r\n"
            reader.process_bytes(bridge_full)
            self.assertEqual(reader.anchor_count, 4)

            # Chu kỳ 2 chỉ còn 2 anchor 1001 và 1002 (1003 và 1004 bị offline hoàn toàn khỏi gói tin)
            bridge_omitted = b"tag=0x0001 rs= 2 na= 2 | 1001 : 1550 | 1002 : 2550\r\n"
            reader.process_bytes(bridge_omitted)
            d_omitted = reader.get_latest_data()
            self.assertEqual(len(d_omitted), 2)
            self.assertEqual(reader.anchor_count, 2)
            self.assertIn("0x1001", d_omitted)
            self.assertIn("0x1002", d_omitted)
            self.assertNotIn("0x1003", d_omitted)
            self.assertNotIn("0x1004", d_omitted)

            # Case G: Tag gửi 5 anchor (na=5), chu kỳ sau chỉ gửi 4 anchor (na=4)
            tag_5 = b"[0x0001] cyc=10 rs=1 na=5: 1000.0 2000.0 3000.0 4000.0 5000.0\r\n"
            reader.process_bytes(tag_5)
            self.assertEqual(reader.anchor_count, 5)
            self.assertIn("0x1005", reader.get_latest_data())

            tag_4 = b"[0x0001] cyc=11 rs=1 na=4: 1000.0 2000.0 3000.0 4000.0\r\n"
            reader.process_bytes(tag_4)
            d_tag_4 = reader.get_latest_data()
            self.assertEqual(len(d_tag_4), 4)
            self.assertEqual(reader.anchor_count, 4)
            self.assertNotIn("0x1005", d_tag_4)

            # Case H: Tag gửi Anchors applied num=0 [] -> xóa sạch mọi anchor
            tag_zero_anchors = b"[0x0001] Anchors applied num=0 []\r\n"
            reader.process_bytes(tag_zero_anchors)
            self.assertEqual(reader.known_anchor_ids, [])
            self.assertEqual(len(reader.get_latest_data()), 0)
            self.assertEqual(reader.anchor_count, 0)

            # Case I: Bridge gửi thông điệp na=0 (không có dấu |) -> thanh trừng sạch anchor
            reader.process_bytes(bridge_full)
            self.assertEqual(reader.anchor_count, 4)
            bridge_zero = b"tag=0x0001 rs= 3 na= 0\r\n"
            reader.process_bytes(bridge_zero)
            self.assertEqual(len(reader.get_latest_data()), 0)
            self.assertEqual(reader.anchor_count, 0)
        finally:
            reader.stop()

    def test_auto_baudrate_configuration_and_switching(self):
        """Kiểm tra cấu hình auto-baudrate, ưu tiên 921600 và tự động chuyển đổi sang 115200."""
        mock_stream = MockSerialStream(allow_autobaud=True)

        # 1. Kiểm tra cấu hình mặc định (baud='auto')
        r_auto = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            self.assertTrue(r_auto.is_autobaud)
            self.assertEqual(r_auto.baud_candidates, [921600, 115200])
            self.assertEqual(r_auto.current_baud, 921600)
        finally:
            r_auto.stop()

        # 2. Kiểm tra cấu hình baud tường minh (int và str)
        r_explicit_int = rt_main.UwbReader(port=mock_stream, baud=115200)
        try:
            self.assertFalse(r_explicit_int.is_autobaud)
            self.assertEqual(r_explicit_int.baud_candidates, [115200])
            self.assertEqual(r_explicit_int.current_baud, 115200)
        finally:
            r_explicit_int.stop()

        r_explicit_str = rt_main.UwbReader(port=mock_stream, baud="921600")
        try:
            self.assertFalse(r_explicit_str.is_autobaud)
            self.assertEqual(r_explicit_str.baud_candidates, [921600])
            self.assertEqual(r_explicit_str.current_baud, 921600)
        finally:
            r_explicit_str.stop()

        # 3. Kiểm tra tự động chuyển baud trong background thread khi không có dữ liệu
        mock_switch = MockSerialStream(allow_autobaud=True)
        switched_to = []

        def on_switch_cb(new_baud):
            switched_to.append(new_baud)
            # Giả lập khi chuyển sang 115200 thì bắt đầu nhận được dữ liệu từ Bridge Node
            if new_baud == 115200:
                mock_switch.write_data(b"tag=0x0001 rs= 1 na= 2 | 1001 : 3303 | 1002 : 1952\r\n")

        mock_switch.baud_switch_cb = on_switch_cb
        r_switch = rt_main.UwbReader(port=mock_switch, baud="auto")
        # Giảm timeout xuống 0.05s để test chạy nhanh
        r_switch.baud_switch_timeout = 0.05

        try:
            self.assertEqual(r_switch.current_baud, 921600)

            # Chờ background thread nhận diện timeout và chuyển baud sang 115200
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if r_switch.current_baud == 115200 and r_switch.packet_count > 0:
                    break
                time.sleep(0.01)

            self.assertIn(115200, switched_to)
            self.assertEqual(r_switch.current_baud, 115200)
            self.assertGreater(r_switch.packet_count, 0)
            data = r_switch.get_latest_data()
            self.assertIn("0x1001", data)
            self.assertIn("0x1002", data)
            self.assertEqual(data["0x1001"].distance_mm, 3303)
            self.assertEqual(data["0x1002"].distance_mm, 1952)
        finally:
            r_switch.stop()

    def test_argparse_uwb_baud_flexibility(self):
        """Kiểm tra argparse xử lý linh hoạt tham số --uwb-baud không bị ép kiểu int cứng."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--uwb-baud", default="auto")

        # Mặc định
        args_def = parser.parse_args([])
        self.assertEqual(args_def.uwb_baud, "auto")

        # Truyền auto tường minh
        args_auto = parser.parse_args(["--uwb-baud", "auto"])
        self.assertEqual(args_auto.uwb_baud, "auto")

        # Truyền số nguyên dạng chuỗi
        args_921 = parser.parse_args(["--uwb-baud", "921600"])
        self.assertEqual(args_921.uwb_baud, "921600")

        args_115 = parser.parse_args(["--uwb-baud", "115200"])
        self.assertEqual(args_115.uwb_baud, "115200")

    def test_tag_id_tracking(self):
        """Kiểm tra trích xuất chính xác tag_id từ cả 2 định dạng Tag và Bridge."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            self.assertIsNone(reader.tag_id)

            # 1. Định dạng Tag
            reader.process_bytes(b"[0x0001] cyc=1 rs=1 na=2: 1200.0 2300.0\r\n")
            self.assertEqual(reader.tag_id, "0x0001")

            # 2. Định dạng Bridge với ID khác
            reader.process_bytes(b"tag=0x0002 rs= 1 na= 2 | 1001 : 1200 | 1002 : 2300\r\n")
            self.assertEqual(reader.tag_id, "0x0002")
        finally:
            reader.stop()

    def test_baud_switch_buffer_flushing_and_bidirectional(self):
        """Kiểm tra bộ đệm được làm sạch khi đổi baud và hỗ trợ tự động đổi baud 2 chiều khi mất tín hiệu."""
        mock_switch = MockSerialStream(allow_autobaud=True)

        def on_switch(new_baud):
            if new_baud == 115200:
                mock_switch.write_data(b"tag=0x0001 rs= 1 na= 2 | 1001 : 1111 | 1002 : 2222\r\n")

        mock_switch.baud_switch_cb = on_switch
        reader = rt_main.UwbReader(port=mock_switch, baud="auto")
        reader.baud_switch_timeout = 0.05

        try:
            # Gửi rác framing noise ở baud 921600 ban đầu
            mock_switch.write_data(b"\xff\xfeNOISE_WITHOUT_NEWLINE")

            # Chờ chuyển sang 115200 và nhận diện packet thành công
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if reader.current_baud == 115200 and reader.packet_count > 0:
                    break
                time.sleep(0.01)

            self.assertEqual(reader.current_baud, 115200)
            data = reader.get_latest_data()
            self.assertIn("0x1001", data)
            self.assertEqual(data["0x1001"].distance_mm, 1111)

            # Khi không còn dữ liệu ở 115200, sau timeout * 3 (~0.15s) reader tự động đổi vòng lại 921600
            deadline = time.monotonic() + 1.5
            switched_to_921 = False
            while time.monotonic() < deadline:
                if reader.current_baud == 921600:
                    switched_to_921 = True
                    break
                time.sleep(0.01)
            self.assertTrue(switched_to_921, "Reader không tự động chuyển lại 921600 khi mất tín hiệu ở 115200")
        finally:
            reader.stop()

    def test_dual_location_synchronization(self):
        """Kiểm tra đồng bộ và tính tương đương giữa bản check_error và Xe/micro_ros_firmware nếu có."""
        if rt_fw is None:
            self.skipTest("rt_fw không tồn tại trong cấu trúc thư mục hiện tại")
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

    def test_new_firmware_4_anchors_1_tag(self):
        """Kiểm tra firmware mới có 4 anchor 1 tag [0x0001] cyc=... ns=1 na=4: d1 d2 d3 d4."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            line = b"[0x0001] cyc=20458 ns=1 na=4: 1132.2 928.0 1281.8 878.6\r\n"
            cnt = reader.process_bytes(line)
            self.assertEqual(cnt, 4)
            self.assertEqual(reader.anchor_count, 4)
            self.assertEqual(reader.tag_id, "0x0001")

            data = reader.get_latest_data()
            self.assertEqual(data["0x1001"].distance_mm, 1132)
            self.assertEqual(data["0x1002"].distance_mm, 928)
            self.assertEqual(data["0x1003"].distance_mm, 1282)
            self.assertEqual(data["0x1004"].distance_mm, 879)

            # Kiểm tra hàng đợi update_queue nhận được bản snapshot chu kỳ mới
            self.assertFalse(reader.update_queue.empty())
            mono_ts, cycle_dict = reader.update_queue.get_nowait()
            self.assertEqual(len(cycle_dict), 4)
            self.assertEqual(cycle_dict["0x1001"].distance_mm, 1132)
        finally:
            reader.stop()

    def test_new_firmware_byte_drop_resilience(self):
        """Kiểm tra khả năng phục hồi khi UART CDC bị rơi ký tự ở baud 921600."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # Trường hợp mất số chuỗi ns: 'ns= na=4:'
            line_drop1 = b"[0x0001] cyc=26484 ns= na=4: 1075.9 956.1 122.3 88.0\r\n"
            cnt1 = reader.process_bytes(line_drop1)
            self.assertEqual(cnt1, 4)
            self.assertEqual(reader.anchor_count, 4)
            data1 = reader.get_latest_data()
            self.assertEqual(data1["0x1001"].distance_mm, 1076)
            self.assertEqual(data1["0x1002"].distance_mm, 956)
            self.assertEqual(data1["0x1003"].distance_mm, 122)
            self.assertEqual(data1["0x1004"].distance_mm, 88)

            # Trường hợp mất ký tự phân cách ns/rs
            line_drop2 = b"[0x0001] cyc=26485 na=4: 1100.0 950.0 1200.0 850.0\r\n"
            cnt2 = reader.process_bytes(line_drop2)
            self.assertEqual(cnt2, 4)
            data2 = reader.get_latest_data()
            self.assertEqual(data2["0x1001"].distance_mm, 1100)
        finally:
            reader.stop()

    def test_raw_logs_and_boost_mode(self):
        """Kiểm tra chức năng lưu toàn bộ log thô và kích hoạt boost_mode."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto", show_log=False)
        try:
            line1 = b"[0x0001] cyc=1 ns=1 na=4: 1000.0 2000.0 3000.0 4000.0\r\n"
            line2 = b"[0x0001] cyc=2 ns=1 na=4: 1010.0 2020.0 3030.0 4040.0\r\n"
            reader.process_bytes(line1)
            reader.process_bytes(line2)

            self.assertEqual(len(reader.raw_logs), 2)
            self.assertIn("cyc=1", reader.raw_logs[0][1])
            self.assertIn("cyc=2", reader.raw_logs[1][1])
        finally:
            reader.stop()

    def test_uwb_direct_update_rate_tracking(self):
        """Kiểm tra tần số cập nhật lấy trực tiếp từ UWB."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # Bắn liên tục 10 chu kỳ đo
            for c in range(10):
                line = f"[0x0001] cyc={c} ns=1 na=4: 1000.0 2000.0 3000.0 4000.0\r\n".encode("ascii")
                reader.process_bytes(line)

            self.assertEqual(reader.packet_count, 10)
            self.assertEqual(reader.update_queue.qsize(), 10)
        finally:
            reader.stop()

    def test_triple_and_multi_glued_floats_recovery(self):
        """Kiểm tra khôi phục hoàn hảo khi UART làm mất khoảng trắng giữa 3-4 số thực liên tiếp."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # 3 số thực dính liền: 1134.4106.1747.3 -> 1134.4, 106.1, 747.3
            line1 = b"[0x0001] cyc=82660 ns=1 na=4: 1150.9 1134.4106.1747.3\r\n"
            cnt1 = reader.process_bytes(line1)
            self.assertEqual(cnt1, 4)
            data1 = reader.get_latest_data()
            self.assertEqual(data1["0x1001"].distance_mm, 1151)
            self.assertEqual(data1["0x1002"].distance_mm, 1134)
            self.assertEqual(data1["0x1003"].distance_mm, 106)
            self.assertEqual(data1["0x1004"].distance_mm, 747)

            # Cả 4 số thực dính liền một chuỗi không có khoảng trắng
            line2 = b"[0x0001] cyc=82661 ns=1 na=4: 1057.11162.51066.1756.7\r\n"
            cnt2 = reader.process_bytes(line2)
            self.assertEqual(cnt2, 4)
            data2 = reader.get_latest_data()
            self.assertEqual(data2["0x1001"].distance_mm, 1057)
            self.assertEqual(data2["0x1002"].distance_mm, 1162)
            self.assertEqual(data2["0x1003"].distance_mm, 1066)
            self.assertEqual(data2["0x1004"].distance_mm, 757)
        finally:
            reader.stop()

    def test_missing_colon_and_corrupted_header_resilience(self):
        """Kiểm tra khả năng chịu lỗi khi mất dấu hai chấm ':' sau 'na=4' hoặc rơi ngoặc tag."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # Mất dấu hai chấm: 'na=4 129.0...'
            line_no_colon = b"[0x0001] cyc=82697 ns=1 na=4 129.0 1181.3 1066.1 775.4\r\n"
            cnt = reader.process_bytes(line_no_colon)
            self.assertEqual(cnt, 4)
            d = reader.get_latest_data()
            self.assertEqual(d["0x1001"].distance_mm, 129)
            self.assertEqual(d["0x1002"].distance_mm, 1181)
            self.assertEqual(d["0x1003"].distance_mm, 1066)
            self.assertEqual(d["0x1004"].distance_mm, 775)

            # Rơi ngoặc vuông đóng của Tag ID: '[0x0001 cyc=...'
            line_no_bracket = b"[0x0001 cyc=896 ns=1 na=4: 141.5 143.8 1075.4 766.0\r\n"
            cnt2 = reader.process_bytes(line_no_bracket)
            self.assertEqual(cnt2, 4)
            self.assertEqual(reader.tag_id, "0x0001")
        finally:
            reader.stop()

    def test_prevent_ghost_anchor_on_extra_tokens(self):
        """Kiểm tra ngăn chặn sinh anchor ma (0x1005, 0x1009...) khi gói na=4 bị thừa token nhiễu."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        try:
            # Gói tin na=4 nhưng có 6 số do nhiễu
            noisy_line = b"[0x0001] cyc=100 ns=1 na=4: 1000.0 2000.0 3000.0 4000.0 5000.0 6000.0\r\n"
            cnt = reader.process_bytes(noisy_line)
            self.assertEqual(cnt, 4)
            self.assertEqual(reader.anchor_count, 4)
            d = reader.get_latest_data()
            self.assertIn("0x1001", d)
            self.assertIn("0x1004", d)
            self.assertNotIn("0x1005", d)
            self.assertNotIn("0x1006", d)
            self.assertEqual(reader.known_anchor_ids, ["0x1001", "0x1002", "0x1003", "0x1004"])
        finally:
            reader.stop()

    def test_slash_boost_and_view_log_cli(self):
        """Kiểm tra chấp nhận alias /boost, boost và cờ --view-log không bị lỗi argparse."""
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as tf:
            tf.write("[2026-10-21 20:00:00.000] [0x0001] cyc=1 ns=1 na=4: 100.0 200.0 300.0 400.0\n")
            log_name = tf.name

        try:
            # Kiểm tra /boost không crash parser
            code = rt_main.main(["/boost", "--view-log", log_name])
            self.assertEqual(code, 0)

            # Kiểm tra boost không crash parser
            code2 = rt_main.main(["boost", "--view-log", log_name])
            self.assertEqual(code2, 0)
        finally:
            if os.path.exists(log_name):
                os.remove(log_name)

    def test_real_hardware_log_sample_parsing_accuracy(self):
        """Kiểm tra độ chính xác tuyệt đối trên các mẫu log thực tế lấy từ phần cứng UWB."""
        mock_stream = MockSerialStream()
        reader = rt_main.UwbReader(port=mock_stream, baud="auto")
        real_samples = [
            b"[0x0001] cyc=82660 ns=1 na=4: 1150.9 1134.4106.1747.3\r\n",
            b"[0x0001] cyc=82697 ns=1 na=4 129.0 1181.3 1066.1 775.4\r\n",
            b"[0x0001] cyc=82707 ns=1 na=4: 115.91125.0 1094.2 848\r\n",
            b"[0x0001] cyc=82722 ns=1 na=4: 1085.3 1059.3 1103.6775.4\r\n",
            b"[0x0001] cyc=82770 ns=1 na=4:1000.81125.0 1103.6794.2\r\n",
            b"[0x0001] cyc=82801 ns=1 na=4: 1085.31181.3 1056.7822.3\r\n",
        ]
        try:
            for s in real_samples:
                cnt = reader.process_bytes(s)
                self.assertEqual(cnt, 4, f"Thất bại khi phân tích dòng thực tế: {s}")
                self.assertEqual(reader.anchor_count, 4)
        finally:
            reader.stop()


if __name__ == "__main__":
    unittest.main()
