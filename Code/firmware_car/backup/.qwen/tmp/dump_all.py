#!/usr/bin/env python3
"""Dump raw capture to file + print ordered frame table (all sizes)."""
import time

import serial

PORT = "/dev/ttyUSB0"
OUT = "/tmp/ttyusb0_capture.bin"
ser = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.2)
ser.reset_input_buffer()
ser.write(b"\x54")
data = b""
end = time.time() + 15.0
while time.time() < end:
    chunk = ser.read(4096)
    if chunk:
        data += chunk
ser.close()
with open(OUT, "wb") as fh:
    fh.write(data)
print(f"captured {len(data)} bytes in 15s -> {OUT}")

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

print(f"frames: {len(frames)}")
for idx, (j, f) in enumerate(frames[:50]):
    print(f"[{idx:>3}] @{j:>6} len={len(f):>3}  {f[:48].hex(' ')}")
