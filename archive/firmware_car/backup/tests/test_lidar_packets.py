import math
import unittest

from lidar_packets import YdPacketDecoder


def packet(samples, first=0, last=64, ct=1):
    fsa, lsa = (first << 1) | 1, (last << 1) | 1
    checksum = 0x55AA ^ fsa ^ lsa ^ ((len(samples) << 8) | ct)
    for sample in samples:
        checksum ^= sample
    return (b"\xaa\x55" + bytes((ct, len(samples))) + fsa.to_bytes(2, "little")
            + lsa.to_bytes(2, "little") + checksum.to_bytes(2, "little")
            + b"".join(x.to_bytes(2, "little") for x in samples))


class DecoderTests(unittest.TestCase):
    def test_valid_packet_decodes_distance_and_frequency(self):
        result = YdPacketDecoder().feed(packet([4000, 8000], ct=101))
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].start)
        self.assertAlmostEqual(result[0].scan_hz, 5)
        self.assertAlmostEqual(result[0].points[0][1], 1)
        self.assertAlmostEqual(result[0].points[1][1], 2)

    def test_corrupt_checksum_and_bad_count_are_rejected(self):
        stream = bytearray(packet([4000]))
        stream[-1] ^= 1
        self.assertEqual(YdPacketDecoder().feed(bytes(stream)), [])
        bad_count = bytearray(packet([4000]))
        bad_count[3] = 81
        self.assertEqual(YdPacketDecoder().feed(bytes(bad_count)), [])

    def test_split_packet_and_noise_resynchronize(self):
        raw = packet([4000])
        decoder = YdPacketDecoder()
        self.assertEqual(decoder.feed(b"noise\xaa"), [])
        self.assertEqual(decoder.feed(raw[:5]), [])
        self.assertEqual(len(decoder.feed(raw[5:])), 1)

    def test_wrap_and_zero_distance(self):
        result = YdPacketDecoder().feed(packet([4000, 0, 4000], first=359*64, last=1*64))
        self.assertEqual(len(result[0].points), 2)
        self.assertTrue(all(0 <= angle < 360 for angle, _ in result[0].points))
        self.assertTrue(all(math.isfinite(angle) for angle, _ in result[0].points))


if __name__ == "__main__":
    unittest.main()
