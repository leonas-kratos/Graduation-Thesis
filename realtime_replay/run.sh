#!/usr/bin/env bash
# ==============================================================================
# run.sh - Tiện ích chạy nhanh Real-time Replay của thuật toán đề xuất FGO-EKF
# ==============================================================================

set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$DIR")"
PYTHON="$ROOT/.venv/bin/python"

if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

MODE="${1:-board}"

case "$MODE" in
    board)
        echo "=== [1] Chạy Realtime Replay trên quỹ đạo Board_Rectangle (NLOS nặng nhất) ==="
        "$PYTHON" "$DIR/run_realtime_replay.py" \
            --csv "$ROOT/Data/Moving/Moving_Rectangle_Board_3and4.csv" \
            --fps 20.0 --speed 1.0 "${@:2}"
        ;;
    rect)
        echo "=== [2] Chạy Realtime Replay trên quỹ đạo Rectangle (Chu vi lớn 8.3m x 3.6m) ==="
        "$PYTHON" "$DIR/run_realtime_replay.py" \
            --csv "$ROOT/Data/Moving/Rectangle_315G2_8294x3609.csv" \
            --fps 20.0 --speed 1.0 "${@:2}"
        ;;
    square)
        echo "=== [3] Chạy Realtime Replay trên quỹ đạo Square (Hình vuông 2.4m x 3.6m) ==="
        "$PYTHON" "$DIR/run_realtime_replay.py" \
            --csv "$ROOT/Data/Moving/Square_315G2_2400x3618mm.csv" \
            --fps 20.0 --speed 1.0 "${@:2}"
        ;;
    bench)
        echo "=== [4] Chạy Benchmark đo độ trễ Latency tối đa (tất cả chu kỳ) ==="
        "$PYTHON" "$DIR/run_realtime_replay.py" \
            --csv "$ROOT/Data/Moving/Moving_Rectangle_Board_3and4.csv" \
            --fps 0 "${@:2}"
        ;;
    gui)
        echo "=== [5] Khởi chạy Giao diện Trực quan hóa Real-time 2D GUI ==="
        "$PYTHON" "$DIR/run_realtime_visualizer.py" \
            --csv "$ROOT/Data/Moving/Moving_Rectangle_Board_3and4.csv" \
            --fps 20.0 --speed 2.0 "${@:2}"
        ;;
    *)
        echo "Cách sử dụng: ./run.sh [board|rect|square|bench|gui]"
        echo "  - board  : Replay quỹ đạo Board_Rectangle (20 Hz)"
        echo "  - rect   : Replay quỹ đạo Rectangle (20 Hz)"
        echo "  - square : Replay quỹ đạo Square (20 Hz)"
        echo "  - bench  : Chạy đo độ trễ latency tối đa (không sleep)"
        echo "  - gui    : Mở giao diện đồ họa 2D trực quan thời gian thực"
        exit 1
        ;;
esac
