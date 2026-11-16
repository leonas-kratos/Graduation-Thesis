#!/bin/bash
# Điều khiển AGV bằng bàn phím qua ROS 2 teleop_twist_keyboard

# Kiểm tra yêu cầu trợ giúp
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Sử dụng: $0"
    echo "Điều khiển robot AGV qua topic /cmd_vel."
    echo "  i : Tiến | , : Lùi | j : Xoay trái | l : Xoay phải | k : Dừng"
    exit 0
fi

# Nhận diện ROS 2 Distro
DETECTED_ROS=""
if [ -n "${ROS_DISTRO:-}" ] && [ -d "/opt/ros/$ROS_DISTRO" ]; then
    DETECTED_ROS="$ROS_DISTRO"
elif [ -d "/opt/ros/jazzy" ];   then DETECTED_ROS="jazzy"
elif [ -d "/opt/ros/kilted" ];  then DETECTED_ROS="kilted"
elif [ -d "/opt/ros/rolling" ]; then DETECTED_ROS="rolling"
elif [ -d "/opt/ros/iron" ];    then DETECTED_ROS="iron"
elif [ -d "/opt/ros/humble" ];  then DETECTED_ROS="humble"
fi

if [ -n "$DETECTED_ROS" ] && [ -f "/opt/ros/$DETECTED_ROS/setup.bash" ]; then
    # shellcheck source=/dev/null
    source "/opt/ros/$DETECTED_ROS/setup.bash"
fi

echo "======================================================"
echo "  ĐIỀU KHIỂN AGV (TELEOP TWIST KEYBOARD)"
echo "  Topic: /cmd_vel"
echo "  Phím : i (tiến), , (lùi), j (trái), l (phải), k (dừng)"
echo "======================================================"

# Phương án 1: Native teleop
if command -v ros2 &>/dev/null && ros2 pkg list 2>/dev/null | grep -q "teleop_twist_keyboard"; then
    ros2 run teleop_twist_keyboard teleop_twist_keyboard
# Phương án 2: Docker (Hỗ trợ cả ARM64 Raspberry Pi và AMD64)
elif command -v docker &>/dev/null; then
    TARGET_ROS="${DETECTED_ROS:-humble}"
    if ! docker image inspect agv-teleop >/dev/null 2>&1; then
        echo "🔧 Đang khởi tạo image agv-teleop siêu nhẹ (hỗ trợ kiến trúc $(uname -m))..."
        if [ -f "$SCRIPT_DIR/Dockerfile.teleop" ]; then
            docker build -t agv-teleop -f "$SCRIPT_DIR/Dockerfile.teleop" "$SCRIPT_DIR"
        else
            printf "FROM ros:%s-ros-base\nRUN apt-get update && apt-get install -y --no-install-recommends ros-%s-teleop-twist-keyboard && rm -rf /var/lib/apt/lists/*\nCMD [\"ros2\", \"run\", \"teleop_twist_keyboard\", \"teleop_twist_keyboard\"]\n" "${TARGET_ROS}" "${TARGET_ROS}" | docker build -t agv-teleop -
        fi
    fi
    DOMAIN="${ROS_DOMAIN_ID:-0}"
    echo "-> Đang mở bàn phím lái robot (agv-teleop) trên ROS_DOMAIN_ID=$DOMAIN..."
    docker run -it --rm --net=host -e ROS_DOMAIN_ID="$DOMAIN" -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp agv-teleop
else
    echo "❌ Lỗi: Không tìm thấy teleop_twist_keyboard."
    echo "   Cài đặt: sudo apt install ros-${DETECTED_ROS:-humble}-teleop-twist-keyboard"
    exit 1
fi
