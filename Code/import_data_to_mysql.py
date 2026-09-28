#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script import dữ liệu UWB CIR từ thư mục Data vào cơ sở dữ liệu MySQL/MariaDB.
Tự động khởi tạo Database, Table và Views nếu chưa tồn tại.
Hỗ trợ cả 2 nhóm dữ liệu:
  1. Phân loại (Classify): Day 1 -> Day 3 (LOS/NLOS, chướng ngại vật có nhãn label)
  2. Định vị quỹ đạo (RMSE): Moving (Square, Rectangle, Straight có timestamp, robot_v, robot_deg)

Lưu ý kỹ thuật:
- Day 1 có 1026 cột (10 cột metadata + 1016 mẫu CIR).
- Day 2 & Day 3 có 60 cột (10 cột metadata + 50 mẫu CIR).
- Moving có 62 cột (12 cột metadata gồm timestamp, robot_V, robot_deg + 50 mẫu CIR).
- Do MySQL/InnoDB giới hạn tối đa 1017 cột/bảng (ERROR 1117: Too many columns),
  các mẫu CIR (CIR0 -> CIR_N) được đóng gói thành kiểu dữ liệu JSON (hoặc mảng JSON).
- Thêm trường `data_type`: 'classify' (cho Day 1->3) và 'rmse' (cho Moving).
- Tạo 2 Views tiện lợi: `classify_measurements` và `moving_measurements`.

Vị trí lưu: Code/import_data_to_mysql.py
"""

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

try:
    import pymysql
    from pymysql.cursors import DictCursor
except ImportError:
    print("[LỖI] Chưa cài đặt thư viện 'pymysql'.")
    print("Vui lòng kích hoạt virtualenv hoặc cài đặt bằng: pip install pymysql")
    sys.exit(1)


# Đường dẫn mặc định đến thư mục Data (nằm cùng cấp với folder Code/)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "Data"

# Cấu hình mặc định MySQL
DEFAULT_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("MYSQL_PORT", 3306))
DEFAULT_USER = os.getenv("MYSQL_USER", "root")
DEFAULT_PASSWORD = os.getenv("MYSQL_PASSWORD", "minhmit2005")
DEFAULT_DATABASE = os.getenv("MYSQL_DATABASE", "uwb_db")
DEFAULT_TABLE = "cir_measurements"
DEFAULT_BATCH_SIZE = 1000


def get_create_table_sql(table_name: str) -> str:
    """Trả về câu lệnh DDL tạo bảng nếu chưa có."""
    return f"""
    CREATE TABLE IF NOT EXISTS `{table_name}` (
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


def migrate_table_if_needed(conn, table_name: str):
    """
    Cập nhật cấu trúc bảng cũ nếu thiếu các cột mới phục vụ dữ liệu Moving / RMSE.
    Đảm bảo an toàn không làm mất dữ liệu hiện có.
    """
    with conn.cursor() as cursor:
        cursor.execute(f"SHOW COLUMNS FROM `{table_name}`;")
        existing_cols = {row[0]: row for row in cursor.fetchall()}

        # 1. Thêm cột data_type nếu chưa có
        if "data_type" not in existing_cols:
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: thêm cột `data_type`...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                ADD COLUMN `data_type` VARCHAR(20) NOT NULL DEFAULT 'classify' AFTER `id`,
                ADD INDEX `idx_data_type` (`data_type`);
            """)

        # 2. Cột label phải cho phép NULL (dữ liệu Moving không có nhãn label)
        label_col = existing_cols.get("label")
        if label_col and label_col[2] == "NO":
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: đổi `label` sang NULLable...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                MODIFY COLUMN `label` INT NULL COMMENT 'Nhãn LOS/NLOS (0: NLOS, 1: LOS, NULL cho rmse)';
            """)

        # 3. Mở rộng cột day lên VARCHAR(20)
        day_col = existing_cols.get("day")
        if day_col and "10" in day_col[1]:
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: mở rộng cột `day` thành VARCHAR(20)...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                MODIFY COLUMN `day` VARCHAR(20) NOT NULL COMMENT 'Ngày thu thập: Day1, Day2, Day3 hoặc Moving';
            """)

        # 4. Thêm các cột dành riêng cho Moving
        if "timestamp" not in existing_cols:
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: thêm cột `timestamp`...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                ADD COLUMN `timestamp` VARCHAR(30) NULL AFTER `label`,
                ADD INDEX `idx_timestamp` (`timestamp`);
            """)

        if "robot_v" not in existing_cols:
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: thêm cột `robot_v`...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                ADD COLUMN `robot_v` FLOAT NULL AFTER `timestamp`;
            """)

        if "robot_deg" not in existing_cols:
            print(f"[*] Đang nâng cấp cấu trúc bảng `{table_name}`: thêm cột `robot_deg`...")
            cursor.execute(f"""
                ALTER TABLE `{table_name}` 
                ADD COLUMN `robot_deg` FLOAT NULL AFTER `robot_v`;
            """)

    conn.commit()


def create_views(conn, table_name: str):
    """Tạo hoặc cập nhật Views phân tách dữ liệu classify và rmse/moving."""
    with conn.cursor() as cursor:
        cursor.execute(f"""
            CREATE OR REPLACE VIEW `classify_measurements` AS 
            SELECT * FROM `{table_name}` WHERE `data_type` = 'classify';
        """)
        cursor.execute(f"""
            CREATE OR REPLACE VIEW `moving_measurements` AS 
            SELECT * FROM `{table_name}` WHERE `data_type` = 'rmse';
        """)
    conn.commit()


def parse_filename(filename: str, is_moving: bool = False):
    """
    Phân tích tên file CSV để trích xuất kịch bản (scenario) và trạng thái tĩnh/động.
    - Day (Classify):
      + BOARD_315G2.csv        -> scenario='BOARD', is_static=False
      + BOARD_Static_315G2.csv -> scenario='BOARD', is_static=True
    - Moving (RMSE):
      + Square_315G2_2400x3618mm.csv -> scenario='Square', is_static=False
      + Rectangle_315G2_8294x3609.csv -> scenario='Rectangle', is_static=False
      + 315G2_forward_6163mm.csv      -> scenario='Straight', is_static=False
    """
    base = Path(filename).stem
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


def ensure_database_and_table(conn_kwargs: dict, db_name: str, table_name: str, reset: bool = False):
    """
    Kết nối đến MySQL, tạo database nếu chưa có, tạo bảng và views nếu chưa có.
    """
    admin_kwargs = {k: v for k, v in conn_kwargs.items() if k != "database"}

    print(f"[*] Kết nối đến máy chủ MySQL tại {admin_kwargs.get('host')}:{admin_kwargs.get('port')} (user: {admin_kwargs.get('user')})...")
    conn = pymysql.connect(**admin_kwargs)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
            print(f"[✓] Database `{db_name}` đã sẵn sàng.")
            cursor.execute(f"USE `{db_name}`;")

            if reset:
                print(f"[!] Cờ --reset được bật: Đang xoá bảng `{table_name}` cũ và các Views liên quan...")
                cursor.execute("DROP VIEW IF EXISTS `classify_measurements`;")
                cursor.execute("DROP VIEW IF EXISTS `moving_measurements`;")
                cursor.execute(f"DROP TABLE IF EXISTS `{table_name}`;")

            create_sql = get_create_table_sql(table_name)
            cursor.execute(create_sql)
            print(f"[✓] Bảng `{table_name}` đã sẵn sàng.")
        conn.commit()

        # Nâng cấp cấu trúc bảng nếu đã có từ trước mà thiếu cột
        migrate_table_if_needed(conn, table_name)

        # Tạo Views
        create_views(conn, table_name)
        print(f"[✓] Các VIEW `classify_measurements` và `moving_measurements` đã sẵn sàng.")
    finally:
        conn.close()


def is_file_already_imported(cursor, table_name: str, day: str, filename: str) -> bool:
    """Kiểm tra file đã từng được import vào bảng chưa để tránh trùng lặp dữ liệu."""
    check_sql = f"SELECT COUNT(*) FROM `{table_name}` WHERE `day` = %s AND `source_file` = %s LIMIT 1;"
    cursor.execute(check_sql, (day, filename))
    count = cursor.fetchone()[0]
    return count > 0


def import_csv_file(conn, file_path: Path, day: str, table_name: str, batch_size: int = 1000) -> int:
    """Đọc 1 file CSV và import dữ liệu theo từng lô (batch) vào MySQL."""
    filename = file_path.name
    is_moving_target = (day.lower() == "moving")

    with conn.cursor() as cursor:
        if is_file_already_imported(cursor, table_name, day, filename):
            print(f"  [→] Bỏ qua: `{day}/{filename}` (dữ liệu file này đã có trong bảng).")
            return 0

    insert_sql = f"""
    INSERT INTO `{table_name}` (
        `data_type`, `day`, `scenario`, `is_static`, `source_file`,
        `label`, `timestamp`, `robot_v`, `robot_deg`,
        `anchor_id`, `range_mm`, `fp_idx`,
        `fp_amp1`, `fp_amp2`, `fp_amp3`, `stdev_noise`,
        `cir_pwr`, `max_noise`, `cir_vector`
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    start_time = time.time()
    total_rows = 0
    batch = []

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            print(f"  [!] File rỗng: {filename}")
            return 0

        header_first = header[0].strip().lower() if header else ""
        file_is_moving = is_moving_target or (header_first == "timestamp")
        data_type = "rmse" if file_is_moving else "classify"
        day_val = "Moving" if file_is_moving else day

        scenario, is_static = parse_filename(filename, is_moving=file_is_moving)
        print(f"  [+] Đang xử lý: `{day_val}/{filename}` | Mục đích: {data_type:<8} | Scenario: {scenario:<10} | Static: {str(is_static):<5}...")

        with conn.cursor() as cursor:
            for line_no, row in enumerate(reader, start=2):
                if not row:
                    continue

                try:
                    if file_is_moving:
                        # Header: timestamp,robot_V,robot_deg,anchor_id,range,FP_IDX,FP_AMP1,FP_AMP2,FP_AMP3,STDEV_NOISE,CIR_PWR,MAX_NOISE,CIR0..CIR49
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
                        # Header: LABEL,anchor_id,range,FP_IDX,FP_AMP1,FP_AMP2,FP_AMP3,STDEV_NOISE,CIR_PWR,MAX_NOISE,CIR0...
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

                    if len(batch) >= batch_size:
                        cursor.executemany(insert_sql, batch)
                        conn.commit()
                        total_rows += len(batch)
                        batch = []

                except Exception as err:
                    print(f"  [!] Lỗi phân tích dòng {line_no} trong {filename}: {err}")
                    continue

            # Nạp nốt số dòng còn lại
            if batch:
                cursor.executemany(insert_sql, batch)
                conn.commit()
                total_rows += len(batch)

    elapsed = time.time() - start_time
    rate = total_rows / elapsed if elapsed > 0 else 0
    print(f"      [✓] Hoàn tất: {total_rows:,} bản ghi trong {elapsed:.2f}s ({rate:,.0f} dòng/giây)")
    return total_rows


def print_database_summary(conn, table_name: str):
    """Hiển thị bảng thống kê dữ liệu hiện có trong MySQL."""
    summary_sql = f"""
    SELECT 
        `data_type`,
        `day`, 
        `scenario`, 
        `is_static`, 
        `source_file`, 
        COUNT(*) AS row_count
    FROM `{table_name}`
    GROUP BY `data_type`, `day`, `scenario`, `is_static`, `source_file`
    ORDER BY `data_type`, `day`, `scenario`, `is_static`;
    """
    total_by_dtype_sql = f"SELECT `data_type`, COUNT(*) FROM `{table_name}` GROUP BY `data_type` ORDER BY `data_type`;"
    total_sql = f"SELECT COUNT(*) AS total FROM `{table_name}`;"

    print("\n" + "=" * 86)
    print(f" BẢNG THỐNG KÊ DỮ LIỆU HIỆN CÓ TRONG MYSQL (`{table_name}`)")
    print("=" * 86)
    print(f"{'Mục đích':<10} | {'Day':<8} | {'Scenario':<10} | {'Static':<7} | {'Source File':<32} | {'Số mẫu':>10}")
    print("-" * 86)

    with conn.cursor() as cursor:
        cursor.execute(summary_sql)
        rows = cursor.fetchall()
        for row in rows:
            dtype_val, day_val, scen_val, static_val, file_val, count_val = row
            static_str = "True" if static_val else "False"
            print(f"{dtype_val:<10} | {day_val:<8} | {scen_val:<10} | {static_str:<7} | {file_val:<32} | {count_val:>10,}")

        print("-" * 86)
        cursor.execute(total_by_dtype_sql)
        for dtype_val, subtotal in cursor.fetchall():
            desc = "Phân loại classify (Day1->Day3)" if dtype_val == "classify" else "Định vị & RMSE (Moving)"
            print(f"  * Tổng nhóm `{dtype_val}` [{desc}]: {subtotal:>10,} mẫu")

        cursor.execute(total_sql)
        total = cursor.fetchone()[0]

    print("-" * 86)
    print(f"{'TỔNG CỘNG TOÀN BỘ SỐ BẢN GHI:':<72} | {total:>10,}")
    print("=" * 86 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tool import dữ liệu CSV UWB CIR vào MySQL (hỗ trợ Classify Day1->3 và Moving RMSE)."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"MySQL Host (mặc định: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"MySQL Port (mặc định: {DEFAULT_PORT})")
    parser.add_argument("--user", default=DEFAULT_USER, help=f"MySQL User (mặc định: {DEFAULT_USER})")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="MySQL Password")
    parser.add_argument("--database", default=DEFAULT_DATABASE, help=f"MySQL Database (mặc định: {DEFAULT_DATABASE})")
    parser.add_argument("--table", default=DEFAULT_TABLE, help=f"Tên bảng (mặc định: {DEFAULT_TABLE})")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Thư mục Data chứa Day1..3 và Moving")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Kích thước batch insert")
    parser.add_argument("--reset", action="store_true", help="Xoá bảng cũ và tạo mới lại từ đầu trước khi import")
    parser.add_argument(
        "--category",
        choices=["all", "classify", "rmse", "moving"],
        default="all",
        help="Nhóm dữ liệu cần nạp: 'classify' (Day1->Day3), 'rmse'/'moving' (Moving), hoặc 'all' (tất cả)"
    )
    parser.add_argument(
        "--day",
        default=None,
        help="Chỉ định thư mục con cụ thể (ví dụ: Day1, Day2, Day3, Moving) để import"
    )
    return parser.parse_args()


def get_target_directories(data_dir: Path, category: str, explicit_day: str = None) -> list:
    """Xác định danh sách các thư mục cần duyệt để import."""
    if explicit_day:
        target_dir = data_dir / explicit_day
        if not target_dir.exists():
            print(f"[LỖI] Thư mục chỉ định không tồn tại: {target_dir}")
            sys.exit(1)
        return [explicit_day]

    # Quét tất cả thư mục Day*
    day_dirs = [d.name for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("Day")]

    def sort_key(name: str):
        suffix = name[3:]
        return int(suffix) if suffix.isdigit() else name

    day_dirs = sorted(day_dirs, key=sort_key)
    has_moving = (data_dir / "Moving").is_dir()

    if category == "classify":
        return day_dirs
    elif category in ("rmse", "moving"):
        return ["Moving"] if has_moving else []
    else:  # "all"
        res = list(day_dirs)
        if has_moving:
            res.append("Moving")
        return res


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()

    if not data_dir.exists():
        print(f"[LỖI] Thư mục dữ liệu không tồn tại: {data_dir}")
        sys.exit(1)

    conn_kwargs = {
        "host": args.host,
        "port": args.port,
        "user": args.user,
        "password": args.password,
        "database": args.database,
        "charset": "utf8mb4",
        "autocommit": False
    }

    print("======================================================================")
    print(" KHỞI ĐỘNG TIẾN TRÌNH IMPORT DỮ LIỆU UWB CIR VÀO MYSQL")
    print(f" Thư mục Data : {data_dir}")
    print(f" Database/Table: {args.database}.{args.table}")
    print(f" Phân nhóm    : {args.category} (Day: {args.day or 'Tự động quét'})")
    print(f" Batch size   : {args.batch_size}")
    print("======================================================================")

    # Bước 1: Đảm bảo database, table và views đã được tạo / nâng cấp
    ensure_database_and_table(conn_kwargs, args.database, args.table, reset=args.reset)

    # Bước 2: Kết nối trực tiếp vào database để import
    conn = pymysql.connect(**conn_kwargs)
    try:
        targets = get_target_directories(data_dir, args.category, args.day)
        print(f"[*] Các thư mục sẽ xử lý: {', '.join(targets)}")
        total_new_imported = 0

        for target in targets:
            target_dir = data_dir / target
            if not target_dir.exists():
                print(f"[!] Không tìm thấy thư mục: {target_dir}")
                continue

            csv_files = sorted(target_dir.glob("*.csv"))
            print(f"\n--- Đang kiểm tra thư mục '{target}' (tìm thấy {len(csv_files)} file CSV) ---")

            for csv_file in csv_files:
                imported_rows = import_csv_file(
                    conn=conn,
                    file_path=csv_file,
                    day=target,
                    table_name=args.table,
                    batch_size=args.batch_size
                )
                total_new_imported += imported_rows

        print(f"\n[✓] Hoàn tất nạp dữ liệu! Tổng số bản ghi mới nạp trong đợt này: {total_new_imported:,}")

        # Bước 3: In bảng tổng hợp dữ liệu từ MySQL
        print_database_summary(conn, args.table)

    except Exception as e:
        conn.rollback()
        print(f"[LỖI TRONG QUÁ TRÌNH IMPORT] {e}")
        raise e
    finally:
        conn.close()


if __name__ == "__main__":
    main()
