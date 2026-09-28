#!/usr/bin/env python3
"""
Script import dữ liệu UWB CIR từ CSV vào MySQL (hỗ trợ Day 1 -> Day 3 và Moving).
- Dữ liệu Day 1 -> Day 3: Phục vụ phân loại (classify), nhãn LOS/NLOS.
- Dữ liệu Moving: Phục vụ định vị và tính sai số quỹ đạo RMSE (rmse), có timestamp, robot_v, robot_deg.
Gom 1016 hoặc 50 mẫu CIR thành 1 cột JSON để tránh lỗi quá số cột của MySQL.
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

BASE_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data")
BATCH_SIZE = 1000
TABLE_NAME = "cir_measurements"

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS `{TABLE_NAME}` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `data_type` VARCHAR(20) NOT NULL DEFAULT 'classify' COMMENT 'Mục đích dữ liệu: classify (Day 1-3) hoặc rmse (Moving)',
    `day` VARCHAR(20) NOT NULL COMMENT 'Ngày hoặc thư mục thu thập: Day1, Day2, Day3, Moving',
    `scenario` VARCHAR(30) NOT NULL COMMENT 'Kịch bản: BOARD, GLASS, LOS, NLOS, TABLE, Square, Rectangle, Straight...',
    `is_static` BOOLEAN NOT NULL DEFAULT 0 COMMENT '1 nếu là đo tĩnh (Static), 0 nếu đo động',
    `source_file` VARCHAR(100) NOT NULL COMMENT 'Tên file CSV gốc',
    `label` INT NULL COMMENT 'Nhãn LOS/NLOS (0: NLOS, 1: LOS...). Dữ liệu Moving (RMSE) để NULL',
    `timestamp` VARCHAR(30) NULL COMMENT 'Thời gian ghi nhận mẫu (Moving)',
    `robot_v` FLOAT NULL COMMENT 'Vận tốc robot m/s (Moving)',
    `robot_deg` FLOAT NULL COMMENT 'Góc quay robot deg (Moving)',
    `anchor_id` VARCHAR(20) NOT NULL COMMENT 'ID của Anchor',
    `range_mm` INT NOT NULL COMMENT 'Khoảng cách đo được (mm)',
    `fp_idx` FLOAT NOT NULL COMMENT 'First path index',
    `fp_amp1` INT COMMENT 'Biên độ first path 1',
    `fp_amp2` INT COMMENT 'Biên độ first path 2',
    `fp_amp3` INT COMMENT 'Biên độ first path 3',
    `stdev_noise` INT COMMENT 'Độ lệch chuẩn nhiễu',
    `cir_pwr` INT COMMENT 'Công suất CIR',
    `max_noise` INT COMMENT 'Nhiễu cực đại',
    `cir_vector` JSON NOT NULL COMMENT 'Vector CIR dạng mảng JSON [CIR0, CIR1, ...]',
    INDEX `idx_data_type` (`data_type`),
    INDEX `idx_day` (`day`),
    INDEX `idx_scenario` (`scenario`),
    INDEX `idx_static` (`is_static`),
    INDEX `idx_source_file` (`source_file`),
    INDEX `idx_label` (`label`),
    INDEX `idx_range` (`range_mm`),
    INDEX `idx_timestamp` (`timestamp`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""

INSERT_SQL = f"""
INSERT INTO `{TABLE_NAME}` (
    `data_type`, `day`, `scenario`, `is_static`, `source_file`,
    `label`, `timestamp`, `robot_v`, `robot_deg`,
    `anchor_id`, `range_mm`, `fp_idx`,
    `fp_amp1`, `fp_amp2`, `fp_amp3`, `stdev_noise`,
    `cir_pwr`, `max_noise`, `cir_vector`
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

def migrate_table_if_needed(conn):
    """Nâng cấp bảng nếu thiếu các trường Moving hoặc data_type."""
    with conn.cursor() as cursor:
        cursor.execute(f"SHOW COLUMNS FROM `{TABLE_NAME}`;")
        existing_cols = {row[0]: row for row in cursor.fetchall()}

        if "data_type" not in existing_cols:
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                ADD COLUMN `data_type` VARCHAR(20) NOT NULL DEFAULT 'classify' AFTER `id`,
                ADD INDEX `idx_data_type` (`data_type`);
            """)

        label_col = existing_cols.get("label")
        if label_col and label_col[2] == "NO":
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                MODIFY COLUMN `label` INT NULL COMMENT 'Nhãn LOS/NLOS (0: NLOS, 1: LOS, NULL cho rmse)';
            """)

        day_col = existing_cols.get("day")
        if day_col and "10" in day_col[1]:
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                MODIFY COLUMN `day` VARCHAR(20) NOT NULL COMMENT 'Ngày thu thập: Day1, Day2, Day3 hoặc Moving';
            """)

        if "timestamp" not in existing_cols:
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                ADD COLUMN `timestamp` VARCHAR(30) NULL AFTER `label`,
                ADD INDEX `idx_timestamp` (`timestamp`);
            """)

        if "robot_v" not in existing_cols:
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                ADD COLUMN `robot_v` FLOAT NULL AFTER `timestamp`;
            """)

        if "robot_deg" not in existing_cols:
            cursor.execute(f"""
                ALTER TABLE `{TABLE_NAME}` 
                ADD COLUMN `robot_deg` FLOAT NULL AFTER `robot_v`;
            """)

        # Tạo Views tiện ích
        cursor.execute(f"""
            CREATE OR REPLACE VIEW `classify_measurements` AS 
            SELECT * FROM `{TABLE_NAME}` WHERE `data_type` = 'classify';
        """)
        cursor.execute(f"""
            CREATE OR REPLACE VIEW `moving_measurements` AS 
            SELECT * FROM `{TABLE_NAME}` WHERE `data_type` = 'rmse';
        """)

    conn.commit()

def parse_filename(filename, is_moving=False):
    """
    Phân tích tên file:
    Ví dụ:
      Classify:
        BOARD_315G2.csv -> scenario='BOARD', is_static=False
        BOARD_Static_315G2.csv -> scenario='BOARD', is_static=True
      Moving:
        Square_315G2_2400x3618mm.csv -> scenario='Square', is_static=False
        Rectangle_315G2_8294x3609.csv -> scenario='Rectangle', is_static=False
        315G2_forward_6163mm.csv -> scenario='Straight', is_static=False
    """
    base = os.path.basename(filename).replace(".csv", "")
    if is_moving:
        base_lower = base.lower()
        if "square" in base_lower:
            return "Square", False
        elif "rect" in base_lower:
            return "Rectangle", False
        elif "forward" in base_lower or "straight" in base_lower:
            return "Straight", False
        return base.split("_")[0], False
    else:
        is_static = "_Static_" in base or base.endswith("_Static")
        parts = base.split("_")
        scenario = parts[0]
        return scenario, is_static

def import_csv_file(conn, file_path, day):
    filename = os.path.basename(file_path)
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT COUNT(*) FROM `{TABLE_NAME}` WHERE day = %s AND source_file = %s", (day, filename))
        if cursor.fetchone()[0] > 0:
            print(f"--> File {day}/{filename} đã có trong database, bỏ qua.")
            return 0

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return 0

        header_first = header[0].strip().lower() if header else ""
        is_moving = (day.lower() == "moving") or (header_first == "timestamp")
        data_type = "rmse" if is_moving else "classify"
        day_val = "Moving" if is_moving else day

        scenario, is_static = parse_filename(file_path, is_moving=is_moving)
        print(f"--> Đang xử lý: {day_val}/{filename} (Mục đích: {data_type}, Kịch bản: {scenario}, Static: {is_static})...")

        start_time = time.time()
        total_rows = 0
        batch = []

        with conn.cursor() as cursor:
            for row in reader:
                if not row:
                    continue

                try:
                    if is_moving:
                        # Moving: timestamp,robot_V,robot_deg,anchor_id,range,FP_IDX,FP_AMP1,FP_AMP2,FP_AMP3,STDEV_NOISE,CIR_PWR,MAX_NOISE,CIR0..CIR49
                        if len(row) < 12:
                            continue
                        label = None
                        ts_str = row[0].strip() if row[0].strip() != "" else None
                        robot_v = float(row[1]) if row[1].strip() != "" else 0.0
                        robot_deg = float(row[2]) if row[2].strip() != "" else 0.0
                        anchor_id = row[3].strip()
                        range_mm = int(row[4])
                        fp_idx = float(row[5])
                        fp_amp1 = int(row[6]) if row[6].strip() != "" else None
                        fp_amp2 = int(row[7]) if row[7].strip() != "" else None
                        fp_amp3 = int(row[8]) if row[8].strip() != "" else None
                        stdev_noise = int(row[9]) if row[9].strip() != "" else None
                        cir_pwr = int(row[10]) if row[10].strip() != "" else None
                        max_noise = int(row[11]) if row[11].strip() != "" else None
                        cir_json = "[" + ",".join(row[12:]) + "]"
                    else:
                        # Classify: LABEL,anchor_id,range,FP_IDX,FP_AMP1,FP_AMP2,FP_AMP3,STDEV_NOISE,CIR_PWR,MAX_NOISE,CIR0...
                        if len(row) < 11:
                            continue
                        label = int(row[0])
                        ts_str = None
                        robot_v = None
                        robot_deg = None
                        anchor_id = row[1].strip()
                        range_mm = int(row[2])
                        fp_idx = float(row[3])
                        fp_amp1 = int(row[4]) if row[4].strip() != "" else None
                        fp_amp2 = int(row[5]) if row[5].strip() != "" else None
                        fp_amp3 = int(row[6]) if row[6].strip() != "" else None
                        stdev_noise = int(row[7]) if row[7].strip() != "" else None
                        cir_pwr = int(row[8]) if row[8].strip() != "" else None
                        max_noise = int(row[9]) if row[9].strip() != "" else None
                        cir_json = "[" + ",".join(row[10:]) + "]"

                    batch.append((
                        data_type, day_val, scenario, is_static, filename,
                        label, ts_str, robot_v, robot_deg,
                        anchor_id, range_mm, fp_idx,
                        fp_amp1, fp_amp2, fp_amp3, stdev_noise,
                        cir_pwr, max_noise, cir_json
                    ))

                    if len(batch) >= BATCH_SIZE:
                        cursor.executemany(INSERT_SQL, batch)
                        conn.commit()
                        total_rows += len(batch)
                        batch = []
                except Exception:
                    continue

            if batch:
                cursor.executemany(INSERT_SQL, batch)
                conn.commit()
                total_rows += len(batch)

    elapsed = time.time() - start_time
    print(f"    ✓ Đã import {total_rows:,} dòng trong {elapsed:.1f}s")
    return total_rows

def main():
    print("=== BẮT ĐẦU IMPORT CSV VÀO MYSQL (UWB CIR DATASET: CLASSIFY & MOVING RMSE) ===")
    conn = pymysql.connect(**DB_CONFIG)

    try:
        with conn.cursor() as cursor:
            cursor.execute(CREATE_TABLE_SQL)
            conn.commit()
        migrate_table_if_needed(conn)
        print("✓ Bảng 'cir_measurements' và các VIEW phân loại/định vị đã sẵn sàng.")

        # Duyệt qua các thư mục dữ liệu: Day1 -> Day3 (Classify) và Moving (RMSE)
        data_folders = ["Day1", "Day2", "Day3", "Moving"]
        total_imported = 0

        for folder in data_folders:
            folder_dir = os.path.join(BASE_DATA_DIR, folder)
            if not os.path.exists(folder_dir):
                continue

            csv_files = sorted(glob.glob(os.path.join(folder_dir, "*.csv")))
            print(f"\n--- Tìm thấy {len(csv_files)} file CSV trong thư mục '{folder}' ---")
            for csv_file in csv_files:
                rows = import_csv_file(conn, csv_file, folder)
                total_imported += rows

        print(f"\n Hoàn tất! Tổng cộng đã nạp thêm {total_imported:,} mẫu vào database.")

        with conn.cursor() as cursor:
            cursor.execute(f"SELECT `data_type`, COUNT(*) FROM `{TABLE_NAME}` GROUP BY `data_type`;")
            print("\n Thống kê theo mục đích dữ liệu:")
            for dtype, cnt in cursor.fetchall():
                role = "Classify (Phân loại Day1->Day3)" if dtype == "classify" else "RMSE (Định vị chuyển động Moving)"
                print(f"  - `{dtype}` [{role}]: {cnt:,} dòng")

    finally:
        conn.close()

if __name__ == "__main__":
    main()
