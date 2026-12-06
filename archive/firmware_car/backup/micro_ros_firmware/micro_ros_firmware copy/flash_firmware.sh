#!/bin/bash
set -e

# ==============================================================================
# Script nạp firmware micro-ROS (STM32F446RET6) qua ST-Link
# Hỗ trợ tự động tìm file .elf / .bin từ STM32CubeIDE hoặc đường dẫn chỉ định
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_PATHS=(
    "$1"
    "$PROJECT_ROOT/Debug/micro_ros_firmware.bin"
    "$PROJECT_ROOT/Debug/micro_ros_firmware.elf"
    "$PROJECT_ROOT/Debug/micro_ros.elf"
    "$PROJECT_ROOT/Release/micro_ros_firmware.elf"
    "$PROJECT_ROOT/Release/micro_ros.elf"
    "$PROJECT_ROOT/build/micro_ros_firmware.bin"
    "$PROJECT_ROOT/build/micro_ros.bin"
)

FIRMWARE_FILE=""

# Tìm file firmware khả dụng
for p in "${CANDIDATE_PATHS[@]}"; do
    if [ -n "$p" ] && [ -f "$p" ]; then
        FIRMWARE_FILE="$p"
        break
    fi
done

# Tìm công cụ nạp: ưu tiên st-flash hoặc STM32_Programmer_CLI
ST_FLASH="$(which st-flash 2>/dev/null || echo "")"

# Tìm STM32_Programmer_CLI: quét mọi phiên bản được cài (2.23.x, 2.24.x, ...)
STM32_CLI=""
# Ưu tiên: tìm trong PATH trước
if command -v STM32_Programmer_CLI &>/dev/null; then
    STM32_CLI="$(which STM32_Programmer_CLI)"
else
    # Tìm theo glob trong thư mục cài đặt chuẩn của STM32CubeProgrammer
    for candidate in "$HOME"/.local/share/stm32cube/bundles/programmer/*/bin/STM32_Programmer_CLI \
                     /opt/stm32cubeprog/bin/STM32_Programmer_CLI \
                     /usr/local/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI; do
        if [ -x "$candidate" ]; then
            STM32_CLI="$candidate"
            break
        fi
    done
fi

if [ -z "$FIRMWARE_FILE" ]; then
    echo "=========================================================="
    echo "ℹ️  Chưa tìm thấy file nhị phân. Đang tự động biên dịch bằng 'make build'..."
    echo "=========================================================="
    if make -C "$PROJECT_ROOT" build-firmware; then
        for p in "${CANDIDATE_PATHS[@]}"; do
            if [ -n "$p" ] && [ -f "$p" ]; then
                FIRMWARE_FILE="$p"
                break
            fi
        done
    fi
fi

if [ -z "$FIRMWARE_FILE" ]; then
    echo "=========================================================="
    echo "❌ KHÔNG TÌM THẤY FILE NHỊ PHÂN CỦA FIRMWARE MICRO-ROS!"
    echo "=========================================================="
    echo "Nguyên nhân: Firmware micro-ROS gốc chưa được build trong thư mục Debug/."
    echo ""
    echo "👉 Cách giải quyết:"
    echo "  1. Chạy lệnh: make build (để tự động biên dịch từ dòng lệnh)"
    echo "  2. Hoặc mở STM32CubeIDE / VS Code STM32 Extension -> Bấm 'Build'"
    echo ""
    echo "Hoặc nếu bạn đã có sẵn file .elf/.bin ở thư mục khác, chạy:"
    echo "  ./flash_firmware.sh /đường/dẫn/đến/file_firmware.elf"
    exit 1
fi

echo "=========================================================="
echo "  PHÁT HIỆN FIRMWARE: $FIRMWARE_FILE"
echo "=========================================================="

TARGET_BIN="$FIRMWARE_FILE"

# Nếu là file .elf thì convert sang .bin
if [[ "$FIRMWARE_FILE" == *.elf ]]; then
    TARGET_BIN="${FIRMWARE_FILE%.elf}.bin"
    echo "Đang chuyển đổi $FIRMWARE_FILE -> $TARGET_BIN..."
    if command -v arm-none-eabi-objcopy &>/dev/null; then
        arm-none-eabi-objcopy -O binary "$FIRMWARE_FILE" "$TARGET_BIN"
    else
        echo "Cảnh báo: Không có arm-none-eabi-objcopy, thử nạp trực tiếp file .elf..."
        TARGET_BIN="$FIRMWARE_FILE"
    fi
fi

echo "=========================================================="
echo "  NẠP FIRMWARE VÀO STM32F446 QUA ST-LINK..."
echo "=========================================================="

if command -v openocd &>/dev/null; then
    echo "Sử dụng OpenOCD (ổn định nhất cho STM32F446)..."
    openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program $TARGET_BIN verify reset exit 0x08000000"
elif [ -n "$STM32_CLI" ]; then
    echo "Sử dụng: $STM32_CLI"
    "$STM32_CLI" -c port=SWD -w "$TARGET_BIN" 0x08000000 -v -rst
elif [ -n "$ST_FLASH" ] && [[ "$TARGET_BIN" == *.bin ]]; then
    echo "Sử dụng: $ST_FLASH"
    $ST_FLASH --reset write "$TARGET_BIN" 0x08000000
else
    echo "❌ Lỗi: Không tìm thấy công cụ nạp thích hợp (openocd / STM32_Programmer_CLI / st-flash)."
    exit 1
fi

echo ""
echo "✅ NẠP THÀNH CÔNG FIRMWARE MICRO-ROS VÀ ĐÃ RESET CHIP!"
echo "👉 Bây giờ bạn có thể cắm Type-C và chạy: ./start_agent.sh"
