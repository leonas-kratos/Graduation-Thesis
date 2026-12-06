#!/usr/bin/env python3
"""Quick probe for a YDLidar on a serial port.

Tries common baud rates, sends the 0x54 start command, and reports whether
YDLidar sync patterns (v1: 54 54 52 / v2: 54 A5 5A) appear in the stream.
Read-only diagnostics; never sends anything else to the device.
"""
import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
BAUDS = [1260000, 258000, 230400, 115200, 1000000, 57600]


def probe(baud: int) -> tuple[int, int, int]:
    ser = serial.Serial(PORT, baud, timeout=2)
    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"\x54")  # YDLidar START command
    data = b""
    end = time.time() + 3.0
    while time.time() < end:
        chunk = ser.read(4096)
        if chunk:
            data += chunk
    ser.close()
    v1 = data.count(b"\x54\x54\x52")
    v2 = data.count(b"\x54\xa5\x5a")
    a5 = data.count(b"\xa5\x5a")
    return len(data), v1 + v2, a5


def main() -> None:
    print(f"Probing {PORT}")
    for baud in BAUDS:
        n, sync, a5 = probe(baud)
        print(f"  baud={baud:>8}: bytes={n:>7} sync_frames={sync:>5} a5_5a={a5:>5}")
        if sync > 5 or (a5 > 50 and n > 1000):
            print(f"  => LIKELY YDLIDAR at baud {baud}")
            return
    print("No clear YDLidar signature found.")


if __name__ == "__main__":
    main()
