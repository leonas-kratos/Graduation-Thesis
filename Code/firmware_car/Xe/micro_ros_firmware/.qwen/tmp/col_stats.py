#!/usr/bin/env python3
"""Column statistics over 60s to identify angle/range/status columns."""
import statistics
import struct
import time

import serial

PORT = "/dev/ttyUSB0"
DUR = 60.0
ser = serial.Serial(PORT, 115200, timeout=2)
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
print(f"captured {len(data)} bytes in {DUR:.0f}s")

frames = []
i = 0
n = len(data)
while i < n:
    j = data.find(b"\xaa\x55", i)
    if j < 0:
        break
    k = data.find(b"\xaa\x55", j + 2)
    if k < 0:
        k = n
    frames.append(data[j:k])
    i = k
big = [f for f in frames if len(f) == 90]
print(f"90B frames: {len(big)}")

# decode: 44 int16 after sync
cols = [[0] * 44 for _ in range(44)]
mat = []
for f in big:
    vals = struct.unpack("<44h", f[2:90])
    mat.append(vals)

print(f"{'col':>3} {'mean':>10} {'stdev':>9} {'min':>7} {'max':>7} {'zero%':>6} {'lag1auto':>9}")
for c in range(44):
    col = [r[c] for r in mat]
    nz = [v for v in col if v != 0]
    mean = statistics.fmean(col)
    sd = statistics.pstdev(col)
    z = 100.0 * (len(col) - len(nz)) / len(col)
    # lag-1 autocorrelation on nonzero
    if len(nz) > 100:
        m = statistics.fmean(nz)
        num = sum((nz[i] - m) * (nz[i+1] - m) for i in range(len(nz) - 1))
        den = sum((v - m) ** 2 for v in nz)
        ac = num / den if den else 0.0
    else:
        ac = float("nan")
    print(f"{c:>3} {mean:>10.1f} {sd:>9.1f} {min(col):>7} {max(col):>7} {z:>5.1f}% {ac:>9.3f}")
