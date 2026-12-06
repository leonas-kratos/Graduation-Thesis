#!/bin/bash
# Khởi động micro-ROS Agent cho AGV STM32F446RE

# Kiểm tra yêu cầu trợ giúp
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    echo "Sử dụng: $0 [CỔNG_SERIAL] [BAUDRATE]"
    echo "Ví dụ:"
    echo "  $0                   # Tự động tìm cổng /dev/ttyUSB* hoặc /dev/ttyACM*"
    echo "  $0 /dev/ttyUSB0      # Chỉ định cổng, baudrate 1500000"
    echo "  $0 /dev/ttyUSB0 115200"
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

if [ -f "$HOME/microros_ws/install/setup.bash" ]; then
    # shellcheck source=/dev/null
    source "$HOME/microros_ws/install/setup.bash"
fi

# Tự động tìm cổng Serial
PORT="${1:-}"
if [ -z "$PORT" ]; then
    # Ưu tiên nhận diện chip CH340 trên bo mạch STM32 (ID: 1a86) hoặc ttyACM
    CH340_PORT="$(ls /dev/serial/by-id/*1a86* 2>/dev/null | head -n 1 || true)"
    if [ -n "$CH340_PORT" ] && [ -e "$CH340_PORT" ]; then
        PORT="$(readlink -f "$CH340_PORT")"
    elif ls /dev/ttyACM* >/dev/null 2>&1; then
        PORT="$(ls /dev/ttyACM* 2>/dev/null | head -n 1)"
    else
        DETECTED_PORT="$(ls /dev/ttyUSB* 2>/dev/null | head -n 1 || true)"
        PORT="${DETECTED_PORT:-/dev/ttyUSB0}"
    fi
fi

BAUD="${2:-1500000}"

echo "======================================================"
echo "  KHỞI ĐỘNG MICRO-ROS AGENT CHO AGV STM32"
echo "  Cổng Serial : $PORT"
echo "  Tốc độ Baud : $BAUD bps"
echo "  (Bấm nút RESET trên STM32 nếu chưa nhận session)"
echo "======================================================"

# Cấp quyền cổng Serial (không chặn nếu không có sudo)
chmod 666 "$PORT" 2>/dev/null || sudo -n chmod 666 "$PORT" 2>/dev/null || true

# Phương án 1: Native micro-ROS Agent
if command -v ros2 &>/dev/null && ros2 pkg list 2>/dev/null | grep -q "micro_ros_agent"; then
    echo "-> Chạy bằng Native micro-ROS Agent..."
    ros2 run micro_ros_agent micro_ros_agent serial --dev "$PORT" -b "$BAUD"
# Phương án 2: Docker (luôn hoạt động sau khi setup)
elif command -v docker &>/dev/null && docker ps >/dev/null 2>&1; then
    DOCKER_IMAGE="microros/micro-ros-agent:${DETECTED_ROS:-jazzy}"
    DOMAIN="${ROS_DOMAIN_ID:-0}"
    echo "-> Chạy bằng Docker image ($DOCKER_IMAGE) trên ROS_DOMAIN_ID=$DOMAIN..."
    docker run -it --rm --net=host --ipc=host -v /dev/shm:/dev/shm -v /dev:/dev --privileged -e ROS_DOMAIN_ID="$DOMAIN" "$DOCKER_IMAGE" \
        serial --dev "$PORT" -b "$BAUD"
else
    echo "❌ Lỗi: Không tìm thấy micro_ros_agent (native hoặc Docker)."
    echo "   Chạy './setup_environment.sh' để cài đặt."
    exit 1
fi
