#!/usr/bin/env python3
"""Dump raw bytes from a serial port and report structure hints."""
import sys
import time
import collections

import serial

PORT = sys.argv[1]
BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

ser = serial.Serial(PORT, BAUD, timeout=2)
time.sleep(0.2)
ser.reset_input_buffer()
ser.write(b"\x54")
data = b""
end = time.time() + DUR
while time.time() < end:
    chunk = ser.read(4096)
    if chunk:
        data += chunk
ser.close()

print(f"baud={BAUD} bytes={len(data)}")
hist = collections.Counter(data)
print("top bytes:", [(hex(k), v) for k, v in hist.most_common(8)])
print("unique bytes:", len(hist), "of 256")
print("first 64:", data[:64].hex(" "))
print("next  64:", data[64:128].hex(" "))

# repeated 4-byte chunks?
if len(data) >= 64:
    first4 = data[:4]
    n_repeat = sum(1 for i in range(0, min(len(data), 4096) - 4, 4) if data[i:i+4] == first4)
    print(f"repeats of first 4 bytes (in 1024B): {n_repeat}/256")

# look for common lidar syncs
for name, pat in [
    ("rplidar A5 5A", b"\xa5\x5a"),
    ("ydlidar v1 54 54 52", b"\x54\x54\x52"),
    ("ydlidar v2 54 A5 5A", b"\x54\xa5\x5a"),
    ("ld19 55 AA", b"\x55\xaa"),
    ("hap 0x55", b"\x55"),
    ("all-FF", b"\xff\xff\xff\xff"),
    ("all-00", b"\x00\x00\x00\x00"),
]:
    print(f"  {name}: {data.count(pat)}")
