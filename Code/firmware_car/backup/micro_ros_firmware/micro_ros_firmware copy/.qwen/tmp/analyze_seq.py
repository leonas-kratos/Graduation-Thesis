#!/usr/bin/env python3
"""Print consecutive 90B frames' int16 values to detect rotation/sawtooth."""
import struct
import time

import serial

PORT = "/dev/ttyUSB0"
ser = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.2)
ser.reset_input_buffer()
ser.write(b"\x54")
data = b""
end = time.time() + 6.0
while time.time() < end:
    chunk = ser.read(4096)
    if chunk:
        data += chunk
ser.close()
print(f"captured {len(data)} bytes in 6s")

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
    frames.append((j, data[j:k]))
    i = k

big = [(j, f) for j, f in frames if len(f) >= 88]
print(f"90B frames: {len(big)} (~{len(big)/6:.0f}/s)")
print("\nFirst 25 consecutive 90B frames (20 int16 each, zeros trimmed):")
for j, f in big[:25]:
    m = (min(40, len(f) - 2)) // 2 * 2
    vals = struct.unpack(f"<{m//2}h", f[2:2 + m])
    nz = list(vals)
    # trim trailing zeros
    while nz and nz[-1] == 0:
        nz.pop()
    print(f"@{j:>6} n={len(nz):>2} {nz}")
