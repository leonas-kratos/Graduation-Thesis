#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script import dữ liệu UWB CIR từ thư mục Data vào cơ sở dữ liệu MySQL/MariaDB.
Tự động khởi tạo Database và Table nếu chưa tồn tại.

Lưu ý kỹ thuật:
- Day 1 có 1026 cột (10 cột metadata + 1016 mẫu CIR).
- Day 2 có 60 cột (10 cột metadata + 50 mẫu CIR).
- Do MySQL/InnoDB giới hạn tối đa 1017 cột/bảng (ERROR 1117: Too many columns),
  các mẫu CIR (CIR0 -> CIR_N) được đóng gói thành kiểu dữ liệu JSON (hoặc mảng JSON).
  Cách tiếp cận này vừa tránh lỗi giới hạn cột, vừa tối ưu hoá dung lượng lưu trữ
  và cho phép truy vấn linh hoạt trong MySQL 5.7+ / MariaDB 10.2+.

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
        `day` VARCHAR(10) NOT NULL COMMENT 'Ngày thu thập: Day1, Day2,...',
        `scenario` VARCHAR(30) NOT NULL COMMENT 'Kịch bản: BOARD, GLASS, LOS, NLOS, TABLE',
        `is_static` BOOLEAN NOT NULL COMMENT '1 nếu là đo tĩnh (Static), 0 nếu đo động',
        `source_file` VARCHAR(100) NOT NULL COMMENT 'Tên file CSV gốc',
        `label` INT NOT NULL COMMENT 'Nhãn LOS/NLOS (0: NLOS, 1: LOS)',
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
        INDEX `idx_day` (`day`),
        INDEX `idx_scenario` (`scenario`),
        INDEX `idx_static` (`is_static`),
        INDEX `idx_source_file` (`source_file`),
        INDEX `idx_label` (`label`),
        INDEX `idx_range` (`range_mm`)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
    """


def parse_filename(filename: str):
    """
    Phân tích tên file CSV để trích xuất kịch bản (scenario) và trạng thái tĩnh/động.
    Ví dụ:
      - BOARD_315G2.csv        -> scenario='BOARD', is_static=False
      - BOARD_Static_315G2.csv -> scenario='BOARD', is_static=True
    """
    base = Path(filename).stem
    is_static = "_Static_" in base or base.endswith("_Static")
    parts = base.split("_")
    scenario = parts[0]
    return scenario, is_static


def ensure_database_and_table(conn_kwargs: dict, db_name: str, table_name: str, reset: bool = False):
    """
    Kết nối đến MySQL (không chỉ định database trước), tạo database nếu chưa có,
    sau đó kết nối vào database và tạo bảng nếu chưa có.
    """
    # Bản sao thông số kết nối loại bỏ db_name
    admin_kwargs = {k: v for k, v in conn_kwargs.items() if k != "database"}

    print(f"[*] Kết nối đến máy chủ MySQL tại {admin_kwargs.get('host')}:{admin_kwargs.get('port')} (user: {admin_kwargs.get('user')})...")
    conn = pymysql.connect(**admin_kwargs)
    try:
        with conn.cursor() as cursor:
            # Tạo database nếu chưa tồn tại
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
            print(f"[✓] Database `{db_name}` đã sẵn sàng.")
            cursor.execute(f"USE `{db_name}`;")

            if reset:
                print(f"[!] Cờ --reset được bật: Đang xoá bảng `{table_name}` cũ nếu có...")
                cursor.execute(f"DROP TABLE IF EXISTS `{table_name}`;")

            # Tạo table nếu chưa có
            create_sql = get_create_table_sql(table_name)
            cursor.execute(create_sql)
            print(f"[✓] Bảng `{table_name}` đã sẵn sàng (đã tạo hoặc đã tồn tại).")
        conn.commit()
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

    with conn.cursor() as cursor:
        if is_file_already_imported(cursor, table_name, day, filename):
            print(f"  [→] Bỏ qua: `{day}/{filename}` (dữ liệu file này đã có trong bảng).")
            return 0

    scenario, is_static = parse_filename(filename)
    print(f"  [+] Đang xử lý: `{day}/{filename}` | Scenario: {scenario:<6} | Static: {str(is_static):<5}...")

    insert_sql = f"""
    INSERT INTO `{table_name}` (
        `day`, `scenario`, `is_static`, `source_file`,
        `label`, `anchor_id`, `range_mm`, `fp_idx`,
        `fp_amp1`, `fp_amp2`, `fp_amp3`, `stdev_noise`,
        `cir_pwr`, `max_noise`, `cir_vector`
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    start_time = time.time()
    total_rows = 0
    batch = []

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            _ = next(reader)  # Bỏ qua dòng header
        except StopIteration:
            print(f"  [!] File rỗng: {filename}")
            return 0

        with conn.cursor() as cursor:
            for line_no, row in enumerate(reader, start=2):
                if not row or len(row) < 11:
                    continue

                try:
                    # 10 cột metadata đầu tiên
                    label = int(row[0])
                    anchor_id = row[1].strip()
                    range_mm = int(row[2])
                    fp_idx = float(row[3])
                    fp_amp1 = int(row[4]) if row[4] != "" else None
                    fp_amp2 = int(row[5]) if row[5] != "" else None
                    fp_amp3 = int(row[6]) if row[6] != "" else None
                    stdev_noise = int(row[7]) if row[7] != "" else None
                    cir_pwr = int(row[8]) if row[8] != "" else None
                    max_noise = int(row[9]) if row[9] != "" else None

                    # Gom các giá trị CIR còn lại thành chuỗi JSON dạng [x1, x2, ...]
                    cir_json = "[" + ",".join(row[10:]) + "]"

                    batch.append((
                        day, scenario, is_static, filename,
                        label, anchor_id, range_mm, fp_idx,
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

            # Nạp nốt số dòng còn lại trong batch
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
        `day`, 
        `scenario`, 
        `is_static`, 
        `source_file`, 
        COUNT(*) AS row_count
    FROM `{table_name}`
    GROUP BY `day`, `scenario`, `is_static`, `source_file`
    ORDER BY `day`, `scenario`, `is_static`;
    """
    total_sql = f"SELECT COUNT(*) AS total FROM `{table_name}`;"

    print("\n" + "=" * 70)
    print(f" BẢNG THỐNG KÊ DỮ LIỆU HIỆN CÓ TRONG MYSQL (`{table_name}`)")
    print("=" * 70)
    print(f"{'Day':<8} | {'Scenario':<10} | {'Static':<7} | {'Source File':<25} | {'Số mẫu':>10}")
    print("-" * 70)

    with conn.cursor() as cursor:
        cursor.execute(summary_sql)
        rows = cursor.fetchall()
        for row in rows:
            day_val, scen_val, static_val, file_val, count_val = row
            static_str = "True" if static_val else "False"
            print(f"{day_val:<8} | {scen_val:<10} | {static_str:<7} | {file_val:<25} | {count_val:>10,}")

        cursor.execute(total_sql)
        total = cursor.fetchone()[0]

    print("-" * 70)
    print(f"{'TỔNG CỘNG SỐ DÒNG:':<56} | {total:>10,}")
    print("=" * 70 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tool import dữ liệu CSV UWB CIR vào MySQL (tự động tạo database và table)."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"MySQL Host (mặc định: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"MySQL Port (mặc định: {DEFAULT_PORT})")
    parser.add_argument("--user", default=DEFAULT_USER, help=f"MySQL User (mặc định: {DEFAULT_USER})")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="MySQL Password")
    parser.add_argument("--database", default=DEFAULT_DATABASE, help=f"MySQL Database (mặc định: {DEFAULT_DATABASE})")
    parser.add_argument("--table", default=DEFAULT_TABLE, help=f"Tên bảng (mặc định: {DEFAULT_TABLE})")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Thư mục Data chứa Day1, Day2")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Kích thước batch insert")
    parser.add_argument("--reset", action="store_true", help="Xoá bảng cũ và tạo mới lại từ đầu trước khi import")
    parser.add_argument(
        "--day",
        default="all",
        help="Chỉ định ngày cụ thể (ví dụ: Day1, Day2, Day3,...) hoặc 'all' để tự động quét tất cả các thư mục Day*"
    )
    return parser.parse_args()


def get_available_days(data_dir: Path) -> list:
    """Tự động quét tất cả các thư mục Day* trong data_dir và sắp xếp theo số thứ tự ngày."""
    day_dirs = [d.name for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("Day")]
    
    def sort_key(name: str):
        suffix = name[3:]
        return int(suffix) if suffix.isdigit() else name

    return sorted(day_dirs, key=sort_key)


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
    print(f" Batch size   : {args.batch_size}")
    print("======================================================================")

    # Bước 1: Đảm bảo database và table đã được tạo
    ensure_database_and_table(conn_kwargs, args.database, args.table, reset=args.reset)

    # Bước 2: Kết nối trực tiếp vào database để import
    conn = pymysql.connect(**conn_kwargs)
    try:
        if args.day == "all":
            days_to_process = get_available_days(data_dir)
            print(f"[*] Chế độ quét tự động: Tìm thấy {len(days_to_process)} ngày trong {data_dir}: {', '.join(days_to_process)}")
        else:
            days_to_process = [args.day]
        total_new_imported = 0

        for day in days_to_process:
            day_dir = data_dir / day
            if not day_dir.exists():
                print(f"[!] Không tìm thấy thư mục: {day_dir}")
                continue

            csv_files = sorted(day_dir.glob("*.csv"))
            print(f"\n--- Đang kiểm tra thư mục {day} (tìm thấy {len(csv_files)} file CSV) ---")

            for csv_file in csv_files:
                imported_rows = import_csv_file(
                    conn=conn,
                    file_path=csv_file,
                    day=day,
                    table_name=args.table,
                    batch_size=args.batch_size
                )
                total_new_imported += imported_rows

        print(f"\n[✓] Hoàn tất nạp dữ liệu! Tổng số bản ghi mới nạp: {total_new_imported:,}")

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
