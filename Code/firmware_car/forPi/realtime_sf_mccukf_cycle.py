#!/usr/bin/env python3
"""
realtime_sf_mccukf_cycle.py
===========================
SF-MCCUKF chu kỳ (bỏ PC).
Kế thừa nguyên bản 100% cấu trúc thực thi, kết nối phần cứng và luồng điều khiển của realtime_lse.py.
"""

import sys
from realtime_pc_ukf import main

if __name__ == "__main__":
    if "--algo" not in sys.argv:
        sys.argv.extend(["--algo", "SF-MCCUKF"])
    sys.exit(main())
