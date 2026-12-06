#!/bin/bash
# ==============================================================================
# SCRIPT SETUP TOÀN DIỆN CHO AGV MICRO-ROS VÀ STM32
# Tự động nhận diện Ubuntu 24.04 (Jazzy) / Ubuntu 22.04 (Humble) / Docker
# Tương thích: Ubuntu 22.04, 24.04 | ROS 2 Humble, Iron, Jazzy, Rolling
# ==============================================================================
set -euo pipefail   # -e: dừng khi lỗi, -u: báo lỗi biến chưa khai báo, -o pipefail: bắt lỗi pipe

# Lưu thư mục gốc ngay từ đầu, TRƯỚC khi bất kỳ lệnh 'cd' nào
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo "  [0/5] KIỂM TRA HỆ ĐIỀU HÀNH VÀ PHIÊN BẢN ROS 2"
echo "=========================================================="

# 1. Nhận diện phiên bản hệ điều hành
if [ -f /etc/os-release ]; then
    # shellcheck source=/dev/null
    . /etc/os-release
    OS_NAME="${NAME:-Linux}"
    OS_VER="${VERSION_ID:-unknown}"
    OS_CODENAME="${VERSION_CODENAME:-unknown}"
    OS_ID="${ID:-linux}"            # ubuntu | debian | raspbian | linuxmint ...
    OS_ID_LIKE="${ID_LIKE:-}"       # debian (với Raspbian)
else
    OS_NAME="Linux"; OS_VER="unknown"; OS_CODENAME="unknown"
    OS_ID="linux";   OS_ID_LIKE=""
fi

# Chuẩn hoá: Raspbian (Pi OS) → xem như debian
if [ "$OS_ID" = "raspbian" ]; then
    OS_ID="debian"
fi
IS_DEBIAN_BASED=false
if [ "$OS_ID" = "debian" ] || echo "$OS_ID_LIKE" | grep -qw "debian"; then
    IS_DEBIAN_BASED=true
fi

echo "Hệ điều hành : $OS_NAME $OS_VER ($OS_CODENAME)"
echo "OS family    : $OS_ID (debian-based: $IS_DEBIAN_BASED)"
echo "Kiến trúc    : $(uname -m)"

# 2. Tự động nhận diện ROS 2 Distro (theo thứ tự ưu tiên)
DETECTED_ROS=""
if [ -n "${ROS_DISTRO:-}" ] && [ -d "/opt/ros/${ROS_DISTRO}" ]; then
    DETECTED_ROS="$ROS_DISTRO"
elif [ -d "/opt/ros/jazzy" ];   then DETECTED_ROS="jazzy"
elif [ -d "/opt/ros/kilted" ];  then DETECTED_ROS="kilted"
elif [ -d "/opt/ros/rolling" ]; then DETECTED_ROS="rolling"
elif [ -d "/opt/ros/iron" ];    then DETECTED_ROS="iron"
elif [ -d "/opt/ros/humble" ];  then DETECTED_ROS="humble"
fi

if [ -z "$DETECTED_ROS" ]; then
    echo "⚠️  Cảnh báo: Chưa tìm thấy ROS 2 trong /opt/ros/!"
    echo "   Script sẽ chỉ cài đặt toolchain và bỏ qua bước build native agent."
    echo "   Hướng dẫn cài ROS 2:"
    case "$OS_CODENAME" in
        noble)   echo "   -> Ubuntu 24.04 : https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html"
                 DETECTED_ROS="jazzy" ;;
        jammy)   echo "   -> Ubuntu 22.04 : https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html"
                 DETECTED_ROS="humble" ;;
        bullseye|bookworm)
                 echo "   -> Raspberry Pi / Debian: https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html"
                 echo "      (Dùng codename 'jammy' cho apt khi thêm repo ROS 2)"
                 DETECTED_ROS="humble" ;;
        *)       echo "   -> Xem: https://docs.ros.org/en/rolling/Installation.html"
                 DETECTED_ROS="humble" ;;
    esac
else
    echo "✅ Phát hiện ROS 2: $DETECTED_ROS"
fi

export ROS_DISTRO="$DETECTED_ROS"

echo "=========================================================="
echo "  [1/5] CÀI ĐẶT CÁC GÓI HỆ THỐNG VÀ EMBEDDED TOOLCHAIN"
echo "=========================================================="

# apt update với xử lý lỗi mạng
echo "Đang cập nhật danh sách gói (sudo apt update)..."
if ! sudo apt update; then
    echo "⚠️  Cảnh báo: apt update thất bại (có thể do mạng hoặc mirror cũ). Thử tiếp tục..."
fi

# 1. Các gói nền tảng tiêu chuẩn (luôn có sẵn trên cả Debian và Ubuntu)
CORE_PACKAGES=(
    build-essential
    cmake
    git
    curl
    wget
    python3-pip
    python3-serial
    minicom
    gcc-arm-none-eabi
    binutils-arm-none-eabi
)

PACKAGES=("${CORE_PACKAGES[@]}")

# 2. Các gói công cụ nạp / vi điều khiển: kiểm tra khả dụng trước khi cài
for opt_pkg in stlink-tools openocd libnewlib-arm-none-eabi; do
    if apt-cache show "$opt_pkg" >/dev/null 2>&1; then
        PACKAGES+=("$opt_pkg")
    fi
done

# 3. colcon: chỉ cài qua apt nếu có trong repo (Ubuntu hoặc máy đã add ROS apt repo)
# Trên Debian / Raspberry Pi OS chuẩn, gói này không có trong apt -> sẽ cài qua pip3 ở bước sau
if apt-cache show python3-colcon-common-extensions >/dev/null 2>&1; then
    PACKAGES+=("python3-colcon-common-extensions")
    echo "  -> Tìm thấy python3-colcon-common-extensions trong apt."
else
    echo "  -> python3-colcon-common-extensions không có trong apt (sẽ cài qua pip3)."
fi

# 4. rosdep: chỉ cài qua apt nếu đúng là python3-rosdep (tránh gói python3-rosdep2 cũ hỏng trên Debian)
if apt-cache show python3-rosdep >/dev/null 2>&1 && ! apt-cache show python3-rosdep 2>/dev/null | grep -q "Package: python3-rosdep2"; then
    PACKAGES+=("python3-rosdep")
    echo "  -> Tìm thấy python3-rosdep trong apt."
else
    echo "  -> python3-rosdep không có trong apt (sẽ cài qua pip3)."
fi

# 5. Thêm gói teleop nếu repo ROS đã được thêm vào apt sources
if apt-cache show "ros-${ROS_DISTRO}-teleop-twist-keyboard" >/dev/null 2>&1; then
    PACKAGES+=("ros-${ROS_DISTRO}-teleop-twist-keyboard")
    echo "  -> Sẽ cài: ros-${ROS_DISTRO}-teleop-twist-keyboard"
else
    echo "  -> Bỏ qua ros-teleop trong apt (sẽ dùng Docker fallback khi lái robot)."
fi

echo "Đang cài đặt các gói hệ thống qua apt..."
# Dùng --fix-missing để bỏ qua các gói bị 404 mirror
if ! sudo apt install -y --fix-missing "${PACKAGES[@]}"; then
    echo "⚠️  Cảnh báo: apt install gặp lỗi với một số gói. Đang thử cài từng gói khả dụng..."
    for pkg in "${PACKAGES[@]}"; do
        sudo apt install -y --fix-missing "$pkg" || echo "⚠️  Bỏ qua gói tạm thời không khả dụng: $pkg"
    done
fi

# 6. Cài đặt colcon và rosdep qua pip3 nếu hệ thống chưa có (rất quan trọng cho Debian / Raspberry Pi)
if ! command -v colcon &>/dev/null; then
    echo "Đang cài đặt colcon qua pip3..."
    python3 -m pip install -U colcon-common-extensions 2>/dev/null || \
    pip3 install -U colcon-common-extensions --break-system-packages 2>/dev/null || \
    echo "⚠️  Không thể cài colcon qua pip3 (không ảnh hưởng nếu chạy agent bằng Docker)."
fi

if ! command -v rosdep &>/dev/null; then
    echo "Đang cài đặt rosdep qua pip3..."
    python3 -m pip install -U rosdep 2>/dev/null || \
    pip3 install -U rosdep --break-system-packages 2>/dev/null || \
    echo "⚠️  Không thể cài rosdep qua pip3."
fi

# 7. Khởi tạo rosdep nếu rosdep khả dụng
if command -v rosdep &>/dev/null; then
    if [ ! -f "/etc/ros/rosdep/sources.list.d/20-default.list" ]; then
        echo "Khởi tạo rosdep..."
        sudo rosdep init 2>/dev/null || true
    fi
    echo "Cập nhật cơ sở dữ liệu rosdep..."
    rosdep update 2>/dev/null || true
else
    echo "ℹ️  rosdep không khả dụng. Bỏ qua bước rosdep (hệ thống sẽ dùng Docker Agent)."
fi

echo "=========================================================="
echo "  [2/5] CẤP QUYỀN TRUY CẬP USB VÀ THIẾT LẬP UDEV RULES"
echo "=========================================================="

# Cấp quyền dialout và plugdev cho user hiện tại
sudo usermod -aG dialout,plugdev "$USER"

# Tạo udev rules cho ST-Link (V1/V2/V2.1/V3) và CH340 / CP210x / FTDI
cat << 'EOF' | sudo tee /etc/udev/rules.d/99-agv-stm32.rules > /dev/null
# ST-Link V1
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="3744", MODE:="0666", GROUP:="plugdev"
# ST-Link V2
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="3748", MODE:="0666", GROUP:="plugdev"
# ST-Link V2.1 (Nucleo boards)
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="374b", MODE:="0666", GROUP:="plugdev"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="3752", MODE:="0666", GROUP:="plugdev"
# ST-Link V3
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="374d", MODE:="0666", GROUP:="plugdev"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="374e", MODE:="0666", GROUP:="plugdev"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="374f", MODE:="0666", GROUP:="plugdev"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="3753", MODE:="0666", GROUP:="plugdev"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="3754", MODE:="0666", GROUP:="plugdev"

# WCH CH340 / CH341 USB Serial (Mạch AGV)
SUBSYSTEMS=="usb", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE:="0666", GROUP:="dialout"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d4", MODE:="0666", GROUP:="dialout"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", MODE:="0666", GROUP:="dialout"

# Silicon Labs CP210x
SUBSYSTEMS=="usb", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE:="0666", GROUP:="dialout"

# FTDI FT232
SUBSYSTEMS=="usb", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", MODE:="0666", GROUP:="dialout"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger
echo "✅ Đã thiết lập udev rules. Lưu ý: Cần đăng xuất/đăng nhập lại để quyền dialout có hiệu lực."

echo "=========================================================="
echo "  [3/5] CẤU HÌNH ARDUINO-CLI VÀ STM32 CORE (BATTERY MONITOR)"
echo "=========================================================="

# Tìm arduino-cli
ARDUINO_CLI_BIN=""
if command -v arduino-cli &>/dev/null; then
    ARDUINO_CLI_BIN="$(which arduino-cli)"
elif [ -x "$HOME/bin/arduino-cli" ]; then
    ARDUINO_CLI_BIN="$HOME/bin/arduino-cli"
elif [ -x "$HOME/.local/bin/arduino-cli" ]; then
    ARDUINO_CLI_BIN="$HOME/.local/bin/arduino-cli"
fi

if [ -z "$ARDUINO_CLI_BIN" ]; then
    echo "Đang cài đặt arduino-cli vào $HOME/.local/bin..."
    mkdir -p "$HOME/.local/bin"
    # Tải với xử lý lỗi rõ ràng, không dùng pipe trực tiếp vào sh
    ARDUINO_INSTALL_SCRIPT="$(mktemp /tmp/arduino-cli-install-XXXX.sh)"
    if curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh -o "$ARDUINO_INSTALL_SCRIPT"; then
        BINDIR="$HOME/.local/bin" sh "$ARDUINO_INSTALL_SCRIPT"
        rm -f "$ARDUINO_INSTALL_SCRIPT"
    else
        rm -f "$ARDUINO_INSTALL_SCRIPT"
        echo "⚠️  Cảnh báo: Không thể tải arduino-cli (kiểm tra kết nối mạng)."
        echo "   Tải thủ công tại: https://github.com/arduino/arduino-cli/releases"
        echo "   Sau khi cài, chạy lại script này."
        # Không exit, tiếp tục setup phần còn lại
    fi
    if [ -x "$HOME/.local/bin/arduino-cli" ]; then
        ARDUINO_CLI_BIN="$HOME/.local/bin/arduino-cli"
    fi
fi

if [ -n "$ARDUINO_CLI_BIN" ]; then
    echo "Sử dụng arduino-cli tại: $ARDUINO_CLI_BIN"
    # Cấu hình board manager URL cho STM32
    mkdir -p "$HOME/.arduino15"
    "$ARDUINO_CLI_BIN" config init \
        --additional-urls https://github.com/stm32duino/BoardManagerFiles/raw/main/package_stmicroelectronics_index.json \
        --overwrite >/dev/null 2>&1 || true
    echo "Cập nhật STM32 core index (có thể mất vài phút)..."
    "$ARDUINO_CLI_BIN" core update-index >/dev/null 2>&1 || true

    if ! "$ARDUINO_CLI_BIN" core list 2>/dev/null | grep -q "STMicroelectronics:stm32"; then
        echo "Cài đặt STMicroelectronics:stm32 core (lần đầu có thể mất 5-15 phút, ~200MB)..."
        "$ARDUINO_CLI_BIN" core install STMicroelectronics:stm32 || \
            echo "⚠️  Cảnh báo: Cài core STM32 thất bại. Chạy lại sau khi kiểm tra mạng."
    else
        echo "✅ STMicroelectronics:stm32 core đã được cài đặt."
    fi
else
    echo "⚠️  Cảnh báo: Bỏ qua bước cấu hình arduino-cli (không tìm thấy)."
fi

echo "=========================================================="
echo "  [4/5] THIẾT LẬP MICRO-ROS AGENT (DOCKER / NATIVE)"
echo "=========================================================="

# Kiểm tra Docker (user có thể chưa ở trong docker group)
DOCKER_AVAILABLE=false
if command -v docker &>/dev/null && docker ps >/dev/null 2>&1; then
    DOCKER_AVAILABLE=true
    echo "🐳 Docker đang hoạt động. Pulling ảnh micro-ros-agent:$ROS_DISTRO..."
    docker pull "microros/micro-ros-agent:$ROS_DISTRO" || \
        docker pull "microros/micro-ros-agent:humble" || \
        echo "⚠️  Cảnh báo: Không thể pull Docker image (kiểm tra mạng). Sẽ pull khi chạy start_agent.sh."
elif command -v docker &>/dev/null; then
    echo "⚠️  Docker có nhưng user '$USER' chưa có quyền chạy Docker."
    echo "   Thêm user vào nhóm docker: sudo usermod -aG docker \$USER"
    echo "   Sau đó đăng xuất/đăng nhập lại và chạy lại script."
else
    echo "ℹ️  Chưa cài Docker trên hệ thống."
    echo "   Gợi ý: Cài Docker (rất nhẹ và khuyên dùng trên Raspberry Pi / Debian để chạy micro-ROS Agent):"
    echo "   curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker \$USER"
fi

# Build Agent Native workspace nếu đã cài ROS 2 đầy đủ
MICROROS_WS="$HOME/microros_ws"
ROS_SETUP="/opt/ros/$ROS_DISTRO/setup.bash"
if [ -f "$ROS_SETUP" ]; then
    # shellcheck source=/dev/null
    source "$ROS_SETUP"

    if [ ! -d "$MICROROS_WS/src/micro_ros_agent" ]; then
        echo "Khởi tạo workspace native micro-ROS tại $MICROROS_WS..."
        mkdir -p "$MICROROS_WS/src"

        (  # Subshell để tránh làm thay đổi thư mục làm việc của script chính
            cd "$MICROROS_WS/src"
            if [ ! -d "micro_ros_setup" ]; then
                git clone -b "$ROS_DISTRO" https://github.com/micro-ROS/micro_ros_setup.git 2>/dev/null || \
                git clone -b humble https://github.com/micro-ROS/micro_ros_setup.git || \
                echo "⚠️  Cảnh báo: Không clone được micro_ros_setup. Kiểm tra kết nối mạng."
            fi

            cd "$MICROROS_WS"
            rosdep install --from-paths src --ignore-src -y || true
            colcon build || true

            if [ -f "install/local_setup.bash" ]; then
                # shellcheck source=/dev/null
                source install/local_setup.bash
                ros2 run micro_ros_setup create_agent_ws.sh || true
                ros2 run micro_ros_setup build_agent.sh || true
            fi
        ) || true  # Subshell fail không làm dừng script chính
    else
        echo "✅ Native micro-ROS Agent workspace đã tồn tại tại $MICROROS_WS."
    fi
else
    echo "ℹ️  ROS 2 chưa được cài. Hệ thống sẽ dùng Docker Agent (chạy ngay được)."
fi

echo "=========================================================="
echo "  [5/5] TẠO FILE CHẠY NHANH TIỆN LỢI (AGENT & TELEOP)"
echo "=========================================================="

# Tạo file start_agent.sh
cat << 'AGENT_EOF' > "$SCRIPT_DIR/start_agent.sh"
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
    DOCKER_IMAGE="microros/micro-ros-agent:${DETECTED_ROS:-humble}"
    echo "-> Chạy bằng Docker image ($DOCKER_IMAGE)..."
    docker run -it --rm --net=host -v /dev:/dev --privileged "$DOCKER_IMAGE" \
        serial --dev "$PORT" -b "$BAUD"
else
    echo "❌ Lỗi: Không tìm thấy micro_ros_agent (native hoặc Docker)."
    echo "   Chạy './setup_environment.sh' để cài đặt."
    exit 1
fi
AGENT_EOF
chmod +x "$SCRIPT_DIR/start_agent.sh"

# Tạo file start_teleop.sh
cat << 'TELEOP_EOF' > "$SCRIPT_DIR/start_teleop.sh"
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
        docker build -t agv-teleop - << EOF_DOCKER
FROM ros:${TARGET_ROS}-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends ros-${TARGET_ROS}-teleop-twist-keyboard && rm -rf /var/lib/apt/lists/*
CMD ["ros2", "run", "teleop_twist_keyboard", "teleop_twist_keyboard"]
EOF_DOCKER
    fi
    echo "-> Đang mở bàn phím lái robot (agv-teleop)..."
    docker run -it --rm --net=host agv-teleop
else
    echo "❌ Lỗi: Không tìm thấy teleop_twist_keyboard."
    echo "   Cài đặt: sudo apt install ros-${DETECTED_ROS:-humble}-teleop-twist-keyboard"
    exit 1
fi
TELEOP_EOF
chmod +x "$SCRIPT_DIR/start_teleop.sh"

echo ""
echo "🎉 SETUP HOÀN TẤT!"
echo ""
echo "Các lệnh sử dụng hệ thống:"
echo "  make flash-firmware   : Nạp firmware micro-ROS vào STM32"
echo "  make flash-arduino    : Nạp firmware đo pin vào Arduino"
echo "  make agent            : Khởi động micro-ROS Agent"
echo "  make teleop           : Lái robot bằng bàn phím"
echo "  make monitor          : Serial Monitor xem % pin"
echo ""
echo "⚠️  Lưu ý: Nếu vừa được thêm vào nhóm 'dialout' hoặc 'docker',"
echo "   cần ĐĂNG XUẤT và ĐĂNG NHẬP LẠI để quyền có hiệu lực!"
