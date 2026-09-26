#!/usr/bin/env python3
"""
Script import dữ liệu UWB CIR từ CSV (Day1 & Day2) vào MySQL.
Gom 1016 mẫu CIR0 -> CIR1015 thành 1 cột JSON để tránh lỗi quá số cột của MySQL.
"""

import os
import glob
import csv
import time
import pymysql

# Cấu hình kết nối MySQL
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "minhmit2005",
    "database": "uwb_db",
    "charset": "utf8mb4",
    "autocommit": False
}

BASE_DATA_DIR = "/home/leonas/Documents/Graduation-Thesis/Data"
BATCH_SIZE = 1000

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS cir_measurements (
    id INT AUTO_INCREMENT PRIMARY KEY,
    day VARCHAR(10) NOT NULL,
    scenario VARCHAR(30) NOT NULL,
    is_static BOOLEAN NOT NULL,
    source_file VARCHAR(100) NOT NULL,
    label INT NOT NULL,
    anchor_id VARCHAR(20) NOT NULL,
    range_mm INT NOT NULL,
    fp_idx FLOAT NOT NULL,
    fp_amp1 INT,
    fp_amp2 INT,
    fp_amp3 INT,
    stdev_noise INT,
    cir_pwr INT,
    max_noise INT,
    cir_vector JSON NOT NULL,
    INDEX idx_day (day),
    INDEX idx_scenario (scenario),
    INDEX idx_label (label),
    INDEX idx_range (range_mm)
);
"""

INSERT_SQL = """
INSERT INTO cir_measurements (
    day, scenario, is_static, source_file,
    label, anchor_id, range_mm, fp_idx,
    fp_amp1, fp_amp2, fp_amp3, stdev_noise,
    cir_pwr, max_noise, cir_vector
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

def parse_filename(filename):
    """
    Phân tích tên file:
    Ví dụ:
      BOARD_315G2.csv -> scenario='BOARD', is_static=False
      BOARD_Static_315G2.csv -> scenario='BOARD', is_static=True
    """
    base = os.path.basename(filename).replace(".csv", "")
    is_static = "_Static_" in base or base.endswith("_Static")
    parts = base.split("_")
    scenario = parts[0]
    return scenario, is_static

def import_csv_file(conn, file_path, day):
    filename = os.path.basename(file_path)
    with conn.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) FROM cir_measurements WHERE day = %s AND source_file = %s", (day, filename))
        if cursor.fetchone()[0] > 0:
            print(f"--> File {day}/{filename} đã có trong database, bỏ qua.")
            return 0

    scenario, is_static = parse_filename(file_path)
    print(f"--> Đang xử lý: {day}/{filename} (Kịch bản: {scenario}, Static: {is_static})...")

    start_time = time.time()
    total_rows = 0

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # Bỏ qua dòng header

        batch = []
        with conn.cursor() as cursor:
            for row in reader:
                if not row or len(row) < 11:
                    continue

                # 10 cột metadata
                label = int(row[0])
                anchor_id = row[1]
                range_mm = int(row[2])
                fp_idx = float(row[3])
                fp_amp1 = int(row[4])
                fp_amp2 = int(row[5])
                fp_amp3 = int(row[6])
                stdev_noise = int(row[7])
                cir_pwr = int(row[8])
                max_noise = int(row[9])

                # Mẫu CIR (Day1: 1016 mẫu, Day2: 50 mẫu) gom thành chuỗi JSON
                cir_json = "[" + ",".join(row[10:]) + "]"

                batch.append((
                    day, scenario, is_static, filename,
                    label, anchor_id, range_mm, fp_idx,
                    fp_amp1, fp_amp2, fp_amp3, stdev_noise,
                    cir_pwr, max_noise, cir_json
                ))

                if len(batch) >= BATCH_SIZE:
                    cursor.executemany(INSERT_SQL, batch)
                    conn.commit()
                    total_rows += len(batch)
                    batch = []

            if batch:
                cursor.executemany(INSERT_SQL, batch)
                conn.commit()
                total_rows += len(batch)

    elapsed = time.time() - start_time
    print(f"    ✓ Đã import {total_rows:,} dòng trong {elapsed:.1f}s")
    return total_rows

def main():
    print("=== BẮT ĐẦU IMPORT CSV VÀO MYSQL (UWB CIR DATASET) ===")
    conn = pymysql.connect(**DB_CONFIG)

    try:
        with conn.cursor() as cursor:
            cursor.execute(CREATE_TABLE_SQL)
            conn.commit()
        print("✓ Bảng 'cir_measurements' đã sẵn sàng.")

        total_imported = 0
        for day in ["Day1", "Day2"]:
            day_dir = os.path.join(BASE_DATA_DIR, day)
            if not os.path.exists(day_dir):
                continue

            csv_files = sorted(glob.glob(os.path.join(day_dir, "*.csv")))
            print(f"\n--- Tìm thấy {len(csv_files)} file CSV trong {day} ---")
            for csv_file in csv_files:
                rows = import_csv_file(conn, csv_file, day)
                total_imported += rows

        print(f"\n Hoàn tất! Tổng cộng đã nạp {total_imported:,} mẫu vào database 'uwb_db.cir_measurements'.")

    finally:
        conn.close()

if __name__ == "__main__":
    main()
