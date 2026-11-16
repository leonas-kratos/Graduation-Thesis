"""Decode the observed YDLIDAR AA 55 triangular ranging packets."""
from dataclasses import dataclass
import math
import struct
from typing import Optional, Tuple


@dataclass(frozen=True)
class ScanPacket:
    points: Tuple[Tuple[float, float], ...]
    start: bool
    scan_hz: Optional[float]
    sample_angles: Tuple[float, ...] = ()
    first_angle: float = 0.0
    wire_size: int = 0
    bytes_after: int = 0


class YdPacketDecoder:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes):
        self.buffer.extend(data)
        packets = []
        while True:
            header = self.buffer.find(b"\xaa\x55")
            if header < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer.endswith(b"\xaa") else b""
                break
            if header:
                del self.buffer[:header]
            if len(self.buffer) < 10:
                break
            ct, count = self.buffer[2], self.buffer[3]
            if not 1 <= count <= 80:
                del self.buffer[0]
                continue
            size = 10 + 2 * count
            if len(self.buffer) < size:
                break
            first, last, checksum = struct.unpack_from("<HHH", self.buffer, 4)
            samples = struct.unpack_from("<" + "H" * count, self.buffer, 10)
            actual = 0x55AA ^ first ^ last ^ (count << 8 | ct)
            for sample in samples:
                actual ^= sample
            if actual != checksum:
                del self.buffer[0]
                continue
            start_angle = (first >> 1) / 64
            end_angle = (last >> 1) / 64
            span = (end_angle - start_angle) % 360
            points = []
            sample_angles = []
            for index, sample in enumerate(samples):
                distance_mm = sample / 4
                if not distance_mm:
                    continue
                angle = start_angle + span * index / (count - 1) if count > 1 else start_angle
                sample_angles.append(angle % 360)
                correction = math.degrees(math.atan(21.8 * (155.3 - distance_mm) / (155.3 * distance_mm)))
                points.append(((angle + correction) % 360, distance_mm / 1000))
            packets.append(ScanPacket(tuple(points), bool(ct & 1),
                                      (ct >> 1) / 10 if ct & 1 else None,
                                      tuple(sample_angles), start_angle, size,
                                      len(self.buffer) - size))
            del self.buffer[:size]
        return packets
