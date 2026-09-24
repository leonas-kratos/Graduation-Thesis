"""
split_io.py
===========
Nguồn sự thật DUY NHẤT cho việc nạp dữ liệu và phân chia tập của bộ dữ liệu UWB.

Vì sao tách riêng
-----------------
``train_model.py`` và ``compare_models.py`` từng giữ **hai bản sao độc lập** của cùng
đoạn mã chia tập. Hai bản đó có thể lệch nhau mà không ai phát hiện, và phép chia chỉ
tồn tại trong bộ nhớ của một tiến trình — muốn kiểm chứng "tập test gồm đúng những
dòng nào" phải chạy lại toàn bộ pipeline.

Sau khi đo được rằng kết quả phụ thuộc rất mạnh vào **cách chia** (chia khối 89,08%
so với chia ngẫu nhiên 98,12%), phép chia trở thành một phần của kết quả khoa học:
nó phải là một **tạo tác cụ thể, kiểm chứng được**, không phải một dòng mã chạy lại
mỗi lần. Module này gom mọi thứ liên quan về một chỗ và ghi ra file ``.npz``.

Quy trình
---------
1. ``python3 Code/make_split.py``  → sinh ``Data/splits/*.npz`` (chạy một lần).
2. ``train_model.py`` / ``compare_models.py`` → chỉ **đọc** npz, không tự chia nữa.

Đổi cấu hình (``PHY_COLS``, ``SPLIT_RATIOS``, …) thì **phải chạy lại** ``make_split.py``.
Đây là chủ ý: phép chia phải là một quyết định tường minh, không phải hệ quả phụ của
việc chạy script.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Seed ──────────────────────────────────────────────────────────────────────
SEED = 456

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "../Data"
RESULT_DIR = BASE_DIR / "../result"
SPLIT_DIR  = DATA_DIR / "splits"

# ── Cấu hình dữ liệu ──────────────────────────────────────────────────────────
# Tên hiển thị theo nhãn; nhãn thật của từng file được đọc từ cột LABEL.
# Nhãn 3 đặt tên "Wall" (vật cản tường) — tên file CSV vẫn là NLOS_*.csv, không
# đổi tên file dữ liệu; ``STATIC_STATE_TO_LABEL`` nhận cả hai khoá.
LABEL_NAMES = {0: "LOS", 1: "Board", 2: "Glass", 3: "Wall"}

# Hậu tố nhận dạng bộ dữ liệu ĐO TĨNH — không bao giờ đưa vào huấn luyện
STATIC_PATTERN = "*Static*.csv"

# ── Cách chia tập ─────────────────────────────────────────────────────────────
SPLIT_MODE   = "block"           # "block" | "random"
SPLIT_RATIOS = (0.6, 0.2, 0.2)   # Train / Val / Test

# Tỉ lệ chia khi test bằng tập tĩnh: không giữ lại mẫu động nào cho test
SPLIT_RATIOS_STATIC_TEST = (0.9, 0.1)

# ── Cửa sổ CIR quanh First Path ───────────────────────────────────────────────
N_CIR          = 50
FP_OFFSET_PRE  = 2     # lấy 2 mẫu trước FP
FP_OFFSET_POST = 48    # lấy 48 mẫu từ FP trở đi → tổng = 2+48 = 50
MAX_CIR_IDX    = 1015  # CIR0..CIR1015

# ── Các đặc trưng kênh lấy thêm ngoài 50 mẫu CIR ──────────────────────────────
# Wu et al. (IEEE IoT-J 2024, Hình 3) dùng 7 đặc trưng cho "57-dimensional mixed
# dataset", trong đó có ``Distance`` (cột ``range``). Ở đây THAY ``range`` bằng
# ``FP_IDX``:
#
#   Bốn nhãn của bộ dữ liệu KHÔNG được đo ở cùng một cự ly (LOS ~3,9 m còn NLOS
#   ~8,5 m), nên ``range`` vừa mang thông tin kênh vừa mã hoá CẤU HÌNH THÍ NGHIỆM.
#   Mô hình dùng nó có thể học "đây là kịch bản đo nào" thay vì học dạng kênh —
#   một confound sẽ sập khi triển khai ở cự ly khác. Đo được: ``range`` một mình
#   nhận đúng 100% NLOS. Nhánh 7 đặc trưng có ``range`` vẫn giữ làm ĐỐI CHỨNG,
#   xem ``result/*_phy7/`` — thẻ ``_phy7`` đã thuộc về nhánh đó, xem ``PHY_TAG``.
#
#   ``FP_IDX`` là vị trí first-path trong mảng CIR — thuộc tính của chính dạng
#   sóng, không phải của kịch bản đo. Đã kiểm tra nó KHÔNG tái hiện confound cự
#   ly: ``FP_IDX`` một mình chỉ nhận đúng 47,85% NLOS (so với 100% của ``range``),
#   và tương quan với ``range`` chỉ −0,2489 trong nội bộ từng phiên đo (so với
#   −0,6302 khi gộp chung — phần lớn tương quan đến từ khác biệt giữa các phiên,
#   tức chính là confound mà ta muốn tránh).
#
# Tên cột trong CSV được ánh xạ trực tiếp, không suy diễn thêm.
PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3",
            "STDEV_NOISE", "MAX_NOISE", "FP_IDX"]
N_PHY    = len(PHY_COLS)      # 7

# False → chỉ dùng 50 mẫu CIR như bản cũ (dùng để đối chiếu, không hồi quy)
USE_PHY  = True

# Số chiều đầu vào thực tế của mô hình
N_IN     = N_CIR + (N_PHY if USE_PHY else 0)   # 57 khi bật, 50 khi tắt

# Thẻ đặc trưng trong tên file/thư mục kết quả.
# Suy từ CHÍNH bộ cột chứ không chỉ từ số lượng: ``_phy7`` đã thuộc nhánh ĐỐI
# CHỨNG cũ (7 đặc trưng có ``range``); bộ 7 đặc trưng mới (có ``FP_IDX``) phải
# mang thẻ khác, nếu không nó sẽ ghi đè và xoá mất nhánh đối chứng đó.
if not USE_PHY:
    PHY_TAG = ""                 # chỉ 50 mẫu CIR
elif "range" in PHY_COLS:
    PHY_TAG = "_phy7"            # nhánh đối chứng có `range`
elif "FP_IDX" in PHY_COLS:
    PHY_TAG = "_phy7_fpidx"      # bộ đặc trưng đang dùng
else:
    PHY_TAG = f"_phy{N_PHY}"


# ══════════════════════════════════════════════════════════════════════════════
# Dò file dữ liệu
# ══════════════════════════════════════════════════════════════════════════════
def discover_data_files():
    """Dò bộ dữ liệu ĐỘNG trong Data/: mọi file CSV TRỪ các file đo tĩnh.

    File đo tĩnh (``*Static*.csv``) bị loại bỏ hoàn toàn khỏi quá trình huấn
    luyện — chúng chỉ dùng để tham chiếu dạng sóng và thống kê cự ly.

    Trả về list[(csv_path, label_int, tên_hiển_thị)] đã sắp xếp theo nhãn.
    """
    paths = sorted(p for p in DATA_DIR.glob("*.csv")
                   if "static" not in p.name.lower())
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào trong {DATA_DIR}")

    entries = []
    for p in paths:
        labels = pd.read_csv(p, usecols=["LABEL"])["LABEL"].astype(int).unique()
        if len(labels) != 1:
            raise ValueError(f"{p.name}: mỗi file chỉ được chứa một nhãn, "
                             f"đang có {sorted(labels.tolist())}")
        lab = int(labels[0])
        entries.append((p, lab, LABEL_NAMES.get(lab, f"Nhãn {lab}")))

    entries.sort(key=lambda e: e[1])
    labs = [e[1] for e in entries]
    if labs != list(range(len(labs))):
        raise ValueError(f"Nhãn các file phải liên tục bắt đầu từ 0, đang có {labs}")

    return entries


DATA_FILES     = discover_data_files()   # [(csv_path, label_int, tên_hiển_thị)]
SKIPPED_STATIC = sorted(p.name for p in DATA_DIR.glob(STATIC_PATTERN))

NUM_CLASSES = len(DATA_FILES)
CLASS_NAMES = [f"{lab}: {name}" for _, lab, name in DATA_FILES]


# ══════════════════════════════════════════════════════════════════════════════
# Trích xuất đặc trưng
# ══════════════════════════════════════════════════════════════════════════════
def extract_fp_window(df: pd.DataFrame) -> np.ndarray:
    """
    Với mỗi dòng trong df:
      - Đọc FP_IDX (index first-path trong mảng CIR)
      - Lấy cửa sổ CIR[fp-2 .. fp+47] (50 mẫu)
      - Clamp chỉ số vào [0, MAX_CIR_IDX]
    Trả về mảng shape (N, 50) kiểu float32.
    """
    # Lấy toàn bộ 1016 cột CIR thành ma trận numpy một lần (nhanh hơn loop)
    all_cir_cols = [f"CIR{i}" for i in range(MAX_CIR_IDX + 1)]
    cir_matrix = df[all_cir_cols].values.astype(np.float32)  # (N, 1016)
    fp_indices = df["FP_IDX"].values.astype(int)             # (N,)

    N = len(df)
    X = np.empty((N, N_CIR), dtype=np.float32)

    for row in range(N):
        fp = fp_indices[row]
        start = max(fp - FP_OFFSET_PRE, 0)
        end   = start + N_CIR
        # Nếu end vượt quá biên, dịch cửa sổ về phía trái
        if end > MAX_CIR_IDX + 1:
            end   = MAX_CIR_IDX + 1
            start = end - N_CIR
        X[row] = cir_matrix[row, start:end]

    return X


def load_file(csv_path: Path, label_int: int, display_name: str):
    """
    Đọc file CSV, trích xuất cửa sổ CIR 50 mẫu quanh FP_IDX,
    trả về (X, y) với y = label_int cho toàn bộ file
    (ưu tiên dùng cột LABEL nếu có, ngược lại gán label_int).
    """
    print(f"  Đang đọc {csv_path.name} ...")
    df = pd.read_csv(csv_path)

    # Kiểm tra cột bắt buộc
    if "FP_IDX" not in df.columns:
        raise KeyError(f"Thiếu cột FP_IDX trong {csv_path.name}")
    if not all(f"CIR{i}" in df.columns for i in range(MAX_CIR_IDX + 1)):
        raise KeyError(f"Thiếu các cột CIR0..CIR{MAX_CIR_IDX} trong {csv_path.name}")

    X = extract_fp_window(df)

    # Ghép thêm các đặc trưng kênh trong PHY_COLS → (N, N_IN)
    if USE_PHY:
        missing = [c for c in PHY_COLS if c not in df.columns]
        if missing:
            raise KeyError(f"Thiếu các cột đặc trưng vật lý {missing} trong {csv_path.name}")
        phy = df[PHY_COLS].to_numpy(dtype=np.float32)
        X = np.hstack([X, phy]).astype(np.float32)

    # Xác định nhãn
    label_col = None
    for cand in ["LABEL", "Label", "label", "target", "y"]:
        if cand in df.columns:
            label_col = cand
            break

    if label_col is not None:
        y = df[label_col].values.astype(np.int64)
        # Nếu nhãn trong file không khớp với label_int ta mong đợi, cảnh báo
        unique_labels = np.unique(y)
        print(f"    → {len(X):,} mẫu × {X.shape[1]} đặc trưng | "
              f"Nhãn từ cột '{label_col}': {unique_labels.tolist()}")
    else:
        y = np.full(len(X), label_int, dtype=np.int64)
        print(f"    → {len(X):,} mẫu × {X.shape[1]} đặc trưng | "
              f"Không có cột nhãn, gán label = {label_int} ({display_name})")

    return X, y


def load_all_data():
    """Nạp & gộp toàn bộ 4 file ĐỘNG thành mảng (N, N_IN), (N,) và ``spans``.

    ``spans`` là danh sách (offset, số_dòng) của từng phiên đo trong mảng gộp —
    nhờ đó mỗi phiên tự đóng góp theo tỉ lệ chia và các nhãn vẫn cân bằng.
    """
    Xs, ys, spans, offset = [], [], [], 0
    for fpath, label_int, display in DATA_FILES:
        if not fpath.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {fpath}")
        X_f, y_f = load_file(fpath, label_int, display)
        Xs.append(X_f)
        ys.append(y_f)
        spans.append((offset, len(X_f)))
        offset += len(X_f)

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    assert X_all.shape[1] == N_IN, \
        f"Đầu vào phải có {N_IN} đặc trưng, đang có {X_all.shape[1]}"
    return X_all, y_all, spans


# ══════════════════════════════════════════════════════════════════════════════
# Tập test đo TĨNH (cross-condition)
# ══════════════════════════════════════════════════════════════════════════════
# Nhãn suy từ TÊN FILE — nguồn chân lý là kịch bản đo, không phải cột LABEL.
# Nhận cả "nlos" (tên file hiện tại) lẫn "wall" (tên hiển thị mới) → cùng nhãn 3,
# nhờ vậy đổi tên file dữ liệu sau này cũng không làm hỏng việc suy nhãn.
STATIC_STATE_TO_LABEL = {"los": 0, "board": 1, "glass": 2, "nlos": 3, "wall": 3}


def static_state_key(csv_path: Path) -> str:
    """'NLOS_Static_315G2.csv' → 'nlos'; 'BOARD_Static.csv' → 'board'."""
    parts = [p for p in re.split(r"[_\-\s]+", csv_path.stem.lower()) if p]
    parts = [p for p in parts if p != "static" and not re.fullmatch(r"\d+g\d+", p)]
    return "_".join(parts) or csv_path.stem.lower()


def load_static_test():
    """Gộp các file Data/*Static*.csv thành một tập test duy nhất.

    Nhãn được suy từ TÊN FILE (kịch bản đo) chứ không lấy từ cột ``LABEL`` —
    cột này từng được ghi không nhất quán giữa các file tĩnh. Nếu cột LABEL có
    mặt và mâu thuẫn với tên file, in cảnh báo để còn đối chiếu bằng mắt.

    Trả về (X, y) đã XÁO TRỘN thứ tự, dùng chung đường trích xuất đặc trưng với
    tập huấn luyện (``load_file``) nên không có khác biệt tiền xử lý.
    """
    paths = sorted(p for p in DATA_DIR.glob(STATIC_PATTERN))
    if not paths:
        raise FileNotFoundError(
            f"Không tìm thấy file đo tĩnh nào khớp Data/{STATIC_PATTERN}")

    Xs, ys, rows = [], [], []
    for p in paths:
        key = static_state_key(p)
        if key not in STATIC_STATE_TO_LABEL:
            print(f"  [!] Bỏ qua {p.name}: không nhận ra trạng thái từ tên file "
                  f"(khoá '{key}')")
            continue
        lab = STATIC_STATE_TO_LABEL[key]

        X_f, y_file = load_file(p, lab, LABEL_NAMES[lab])
        found = sorted(np.unique(y_file).tolist())
        if found != [lab]:
            print(f"      [!] Cột LABEL trong {p.name} là {found} nhưng tên file "
                  f"ứng với nhãn {lab} ({LABEL_NAMES[lab]}) → dùng nhãn {lab} "
                  f"theo tên file")
        y_f = np.full(len(X_f), lab, dtype=np.int64)

        Xs.append(X_f)
        ys.append(y_f)
        rows.append((p.name, LABEL_NAMES[lab], lab, len(X_f)))

    if not Xs:
        raise ValueError("Không đọc được file đo tĩnh nào hợp lệ")

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)

    print("\n  Tập test TĨNH (nhãn suy từ tên file):")
    print(f"    {'File':<28}{'Trạng thái':<12}{'Nhãn':>6}{'Số mẫu':>10}")
    for name, disp, lab, n in rows:
        print(f"    {name:<28}{disp:<12}{lab:>6}{n:>10,}")
    print(f"    {'Tổng':<28}{'':<12}{'':>6}{len(X):>10,}")

    # Xáo trộn thứ tự mẫu test (không đổi thành phần tập)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


# ══════════════════════════════════════════════════════════════════════════════
# Phân chia tập dữ liệu
# ══════════════════════════════════════════════════════════════════════════════
def blocked_split(spans, ratios=SPLIT_RATIOS):
    """Chia mỗi file thành các khối LIÊN TỤC theo đúng thứ tự thời gian đã đo.

    ``spans`` là danh sách (offset, số_dòng) của từng file trong mảng gộp, nhờ
    đó mỗi phiên đo tự đóng góp theo tỉ lệ ``ratios`` và các nhãn vẫn cân bằng.
    Khác với chia ngẫu nhiên, tập test là một ĐOẠN của phiên đo: mô hình chưa
    từng thấy vùng đặc trưng đó, thay vì được huấn luyện trên các mẫu nằm xen
    kẽ ngay cạnh nó.

    ``ratios`` có thể chỉ gồm 2 phần tử (Train / Val) khi tập test lấy từ nguồn
    khác — lúc đó tập test trả về mảng rỗng.
    """
    tr, va, te = [], [], []
    for lo, n in spans:
        a = lo + int(n * ratios[0])
        b = a + int(n * ratios[1])
        tr += range(lo, a)
        va += range(a, b)
        te += range(b, lo + n)
    return np.array(tr), np.array(va), np.array(te)


def random_split(y_all, ratios=SPLIT_RATIOS):
    """Shuffle toàn bộ rồi chia stratified theo ``ratios``, trả chỉ số gốc.

    ``ratios`` có thể chỉ gồm 2 phần tử (Train / Val) khi tập test lấy từ
    nguồn khác — lúc đó tập test trả về mảng rỗng.
    """
    rng     = np.random.RandomState(SEED)
    perm    = rng.permutation(len(y_all))
    y_perm  = y_all[perm]
    idx_all = np.arange(len(y_all))

    idx_tr, idx_rest = train_test_split(
        idx_all, test_size=1.0 - ratios[0], random_state=SEED, stratify=y_perm)

    if len(ratios) < 3:
        return perm[idx_tr], perm[idx_rest], np.array([], dtype=int)

    idx_va, idx_te = train_test_split(
        idx_rest, test_size=ratios[2] / (ratios[1] + ratios[2]),
        random_state=SEED, stratify=y_perm[idx_rest])
    return perm[idx_tr], perm[idx_va], perm[idx_te]


def shuffle_each(indices, seed=SEED):
    """Xáo trộn thứ tự bên trong từng tập (không đổi thành phần của tập)."""
    rng = np.random.RandomState(seed)
    return tuple(rng.permutation(ix) for ix in indices)


def report_split(idx_tr, idx_va, idx_te, y_all):
    """In bảng phân bố số mẫu mỗi nhãn trong các tập động (test có thể rỗng)."""
    print(f"  {'Nhãn':<12}{'Train':>9}{'Val':>9}{'Test':>9}")
    for c, cname in enumerate(CLASS_NAMES):
        te = int((y_all[idx_te] == c).sum()) if len(idx_te) else 0
        print(f"  {cname:<12}"
              f"{int((y_all[idx_tr] == c).sum()):>9,}"
              f"{int((y_all[idx_va] == c).sum()):>9,}"
              f"{te:>9,}")
    print(f"  {'Tổng':<12}{len(idx_tr):>9,}{len(idx_va):>9,}{len(idx_te):>9,}")


# ══════════════════════════════════════════════════════════════════════════════
# Đóng băng phép chia ra file .npz
# ══════════════════════════════════════════════════════════════════════════════
def split_path(split_mode, test_source, phy_tag=None):
    """Đường dẫn npz cho một cấu hình chia.

    Tên file ghi cả ``SPLIT_MODE`` ngay cả ở chế độ test tĩnh, vì chế độ tĩnh vẫn
    chia train/val theo ``block`` HOẶC ``random`` — hai cấu hình đó cho ra hai tập
    train khác nhau, không được phép ghi đè lên nhau.
    """
    tag = PHY_TAG if phy_tag is None else phy_tag
    if test_source == "static":
        return SPLIT_DIR / f"split_statictest_{split_mode}{tag}.npz"
    return SPLIT_DIR / f"split_{split_mode}{tag}.npz"


def build_split(split_mode=None, test_source="dynamic", verbose=True):
    """Dựng phép chia: nạp dữ liệu → chia → xáo trộn trong từng tập → cắt mảng.

    Xáo trộn **trước khi trả về** để mảng đã ở thứ tự cuối cùng; bước huấn luyện
    vì thế không xáo trộn lại, nhờ đó kết quả tái lập đúng số đã đo.
    """
    split_mode = SPLIT_MODE if split_mode is None else split_mode
    ratios = SPLIT_RATIOS_STATIC_TEST if test_source == "static" else SPLIT_RATIOS

    if verbose:
        print(f"\n  Nạp {NUM_CLASSES} file động ...")
    X_all, y_all, spans = load_all_data()

    if verbose:
        print(f"  Đã gộp: {len(X_all):,} mẫu × {X_all.shape[1]} đặc trưng")
        for c, cname in enumerate(CLASS_NAMES):
            print(f"    Nhãn {cname}: {(y_all == c).sum():,} mẫu")
        print(f"\n  Chia tập {('/'.join(f'{r*100:.0f}' for r in ratios))} "
              f"| chế độ '{split_mode}' | test nguồn '{test_source}'")

    if split_mode == "block":
        idx_tr, idx_va, idx_te = blocked_split(spans, ratios)
    else:
        idx_tr, idx_va, idx_te = random_split(y_all, ratios)

    if verbose:
        report_split(idx_tr, idx_va, idx_te, y_all)

    idx_tr, idx_va, idx_te = shuffle_each((idx_tr, idx_va, idx_te))

    X_tr, y_tr = X_all[idx_tr], y_all[idx_tr]
    X_va, y_va = X_all[idx_va], y_all[idx_va]
    if test_source == "static":
        if verbose:
            print()
        X_te, y_te = load_static_test()
        idx_te = np.array([], dtype=np.int32)
    else:
        X_te, y_te = X_all[idx_te], y_all[idx_te]

    return {
        "X_tr": X_tr.astype(np.float32), "y_tr": y_tr.astype(np.int64),
        "X_va": X_va.astype(np.float32), "y_va": y_va.astype(np.int64),
        "X_te": X_te.astype(np.float32), "y_te": y_te.astype(np.int64),
        "idx_tr": idx_tr.astype(np.int32),
        "idx_va": idx_va.astype(np.int32),
        "idx_te": idx_te.astype(np.int32),
        "spans": np.array(spans, dtype=np.int32),
        "files": np.array([p.name for p, _, _ in DATA_FILES]),
        "meta": _make_meta(split_mode, test_source, ratios, y_all),
    }


def _make_meta(split_mode, test_source, ratios, y_all):
    """Metadata mô tả phép chia — dùng để phát hiện npz đã cũ."""
    return {
        "N_CIR": N_CIR, "N_PHY": N_PHY, "N_IN": N_IN,
        "PHY_COLS": list(PHY_COLS), "USE_PHY": USE_PHY,
        "SPLIT_MODE": split_mode, "TEST_SOURCE": test_source,
        "ratios": list(ratios), "SEED": SEED,
        "NUM_CLASSES": NUM_CLASSES, "CLASS_NAMES": list(CLASS_NAMES),
        "files": [p.name for p, _, _ in DATA_FILES],
        "n_total": int(len(y_all)),
        "sha1_y_all": hashlib.sha1(np.ascontiguousarray(y_all).tobytes()).hexdigest(),
    }


def save_split(path, payload):
    """Ghi phép chia ra ``.npz`` (nén). Metadata lưu dưới dạng chuỗi JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X_tr=payload["X_tr"], y_tr=payload["y_tr"],
        X_va=payload["X_va"], y_va=payload["y_va"],
        X_te=payload["X_te"], y_te=payload["y_te"],
        idx_tr=payload["idx_tr"], idx_va=payload["idx_va"], idx_te=payload["idx_te"],
        spans=payload["spans"], files=payload["files"],
        meta=np.array(json.dumps(payload["meta"], ensure_ascii=False)),
    )
    return path


def load_split(path, split_mode=None, test_source="dynamic", verbose=True):
    """Đọc phép chia đã đóng băng và KIỂM TRA nó khớp cấu hình hiện tại.

    Lệch ``N_IN`` / ``PHY_COLS`` / ``SPLIT_MODE`` / ``TEST_SOURCE`` / ``ratios``
    thì dừng ngay kèm lệnh cần chạy lại, thay vì âm thầm huấn luyện trên một phép
    chia cũ. Không có cơ chế tự tính lại — tự tính lại trong im lặng sẽ phá bỏ
    chính tính chất "đóng băng" mà file npz mang lại.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có file phép chia: {path}\n"
            f"  → chạy trước:  python3 Code/make_split.py")

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        _check_meta(meta, path, split_mode, test_source)
        payload = {k: z[k] for k in
                   ("X_tr", "y_tr", "X_va", "y_va", "X_te", "y_te",
                    "idx_tr", "idx_va", "idx_te", "spans", "files")}
    payload["meta"] = meta

    if verbose:
        print(f"  Đã nạp phép chia đóng băng: {path.name}")
        print(f"    Train {len(payload['y_tr']):,} | Val {len(payload['y_va']):,} | "
              f"Test {len(payload['y_te']):,} mẫu × {payload['X_tr'].shape[1]} đặc trưng")
        print(f"    sha1(y_all) = {meta['sha1_y_all'][:16]}…")
    return payload


def _check_meta(meta, path, split_mode, test_source):
    """Đối chiếu metadata trong npz với cấu hình hiện tại; lệch → dừng."""
    expected = {
        "N_IN": N_IN,
        "PHY_COLS": list(PHY_COLS),
        "USE_PHY": USE_PHY,
        "ratios": list(SPLIT_RATIOS_STATIC_TEST if test_source == "static"
                       else SPLIT_RATIOS),
    }
    if split_mode is not None:
        expected["SPLIT_MODE"] = split_mode
    expected["TEST_SOURCE"] = test_source

    bad = [f"{k}: npz={meta.get(k)!r} ≠ hiện tại={v!r}"
           for k, v in expected.items() if meta.get(k) != v]
    if bad:
        raise ValueError(
            f"File phép chia {path.name} không khớp cấu hình hiện tại:\n  - "
            + "\n  - ".join(bad)
            + "\n  → chạy lại:  python3 Code/make_split.py")
