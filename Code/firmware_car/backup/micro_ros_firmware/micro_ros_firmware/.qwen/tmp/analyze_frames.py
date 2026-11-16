#!/usr/bin/env python3
"""Analyze frame structure of the device on /dev/ttyUSB0 @115200."""
import struct
import sys
import time

import serial

PORT = "/dev/ttyUSB0"
ser = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.2)
ser.reset_input_buffer()
ser.write(b"\x54")
data = b""
end = time.time() + 5.0
while time.time() < end:
    chunk = ser.read(4096)
    if chunk:
        data += chunk
ser.close()
print(f"captured {len(data)} bytes in 5s ({len(data)//1000} B/s)")

# find sync positions
syncs = []
i = 0
while True:
    i = data.find(b"\xaa\x55", i)
    if i < 0:
        break
    syncs.append(i)
    i += 1
print(f"AA55 occurrences: {len(syncs)}")
if len(syncs) >= 3:
    gaps = [b - a for a, b in zip(syncs, syncs[1:])]
    print("gaps (first 30):", gaps[:30])
    import statistics
    print("median gap:", statistics.median(gaps), "min:", min(gaps), "max:", max(gaps))

# show region around first syncs
for s in syncs[:3]:
    print(f"\n--- frame @ {s} ---")
    print(data[s:s + 60].hex(" "))

# try float decode of payload after 4-byte header (sync + 2 bytes)
s0 = syncs[0]
payload = data[s0 + 4:s0 + 4 + 40]
print("\nfloats after 4-byte header:")
for k in range(0, len(payload) - 3, 4):
    v = struct.unpack("<f", payload[k:k+4])[0]
    print(f"  {v!r}")
