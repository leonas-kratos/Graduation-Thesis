#!/usr/bin/env python3
"""Long capture: segment stream at AA55, show how int16 values evolve over time."""
import struct
import time

import serial

PORT = "/dev/ttyUSB0"
ser = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.2)
ser.reset_input_buffer()
ser.write(b"\x54")
data = b""
end = time.time() + 10.0
t0 = time.time()
while time.time() < end:
    chunk = ser.read(4096)
    if chunk:
        data += chunk
ser.close()
print(f"captured {len(data)} bytes in 10s")

# segment at every AA55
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

lens = [len(f) for _, f in frames]
from collections import Counter
print("frame length histogram:", Counter(lens).most_common(8))

# For 90-byte frames, decode 20 int16s and print first/last of a window
big = [(j, f) for j, f in frames if len(f) >= 44]
print(f"big frames: {len(big)}")
for idx, (j, f) in enumerate(big[:: max(1, len(big) // 12)][:12]):
    vals = struct.unpack("<%dh" % (len(f) // 2), f[2:len(f) // 2 * 2])
    nz = [v for v in vals if v != 0]
    print(f"  @{j:>6} ({len(f)}B) vals={nz[:22]}")

# Also show a run of 3 consecutive 90B frames in detail
print("\nThree consecutive 90B frames:")
shown = 0
for j, f in frames:
    if len(f) >= 90:
        vals = struct.unpack("<20h", f[2:42])
        print(f"  @{j}: {list(vals)}")
        shown += 1
        if shown >= 3:
            break
