#!/bin/bash
set -e

# ==============================================================================
# Script biên dịch và nạp firmware Arduino đo pin cho STM32F446RE (AGV Board)
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKETCH_DIR="${PROJECT_ROOT}/arduino/battery_monitor"
BUILD_DIR="${SKETCH_DIR}/build"
BIN_FILE="${BUILD_DIR}/battery_monitor.ino.bin"
FQBN="STMicroelectronics:stm32:GenF4:pnum=GENERIC_F446RETX,xserial=generic,usb=none"

# Tìm arduino-cli
if command -v arduino-cli &>/dev/null; then
    ARDUINO_CLI="arduino-cli"
elif [ -x "$HOME/bin/arduino-cli" ]; then
    ARDUINO_CLI="$HOME/bin/arduino-cli"
elif [ -x "$HOME/.local/bin/arduino-cli" ]; then
    ARDUINO_CLI="$HOME/.local/bin/arduino-cli"
else
    echo "❌ Lỗi: Không tìm thấy arduino-cli. Vui lòng cài đặt arduino-cli."
    exit 1
fi

echo "=========================================================="
echo "  1. BIÊN DỊCH ARDUINO SKETCH (STM32F446RET6)"
echo "=========================================================="
mkdir -p "${BUILD_DIR}"
${ARDUINO_CLI} compile --fqbn "${FQBN}" --output-dir "${BUILD_DIR}" "${SKETCH_DIR}"

if [ ! -f "${BIN_FILE}" ]; then
    echo "❌ Lỗi: Không tạo được file nhị phân ${BIN_FILE}"
    exit 1
fi

echo "✅ Biên dịch thành công: ${BIN_FILE}"
echo ""
echo "=========================================================="
echo "  2. NẠP FIRMWARE VÀO STM32 QUA ST-LINK"
echo "=========================================================="

# Kiểm tra công cụ nạp: ưu tiên st-flash, sau đó đến STM32_Programmer_CLI hoặc openocd
if command -v st-flash &>/dev/null; then
    echo "Đang nạp bằng st-flash..."
    st-flash --reset write "${BIN_FILE}" 0x08000000
elif command -v STM32_Programmer_CLI &>/dev/null; then
    echo "Đang nạp bằng STM32_Programmer_CLI..."
    STM32_Programmer_CLI -c port=SWD -w "${BIN_FILE}" 0x08000000 -v -rst
elif command -v openocd &>/dev/null; then
    echo "Đang nạp bằng OpenOCD..."
    openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
        -c "program ${BIN_FILE} verify reset exit 0x08000000"
else
    echo "❌ Không tìm thấy công cụ nạp (st-flash / STM32_Programmer_CLI / openocd)."
    echo "   Bạn có thể cài đặt stlink-tools: sudo apt install stlink-tools"
    exit 1
fi

echo "✅ NẠP HOÀN TẤT VÀ RESET CHIP THÀNH CÔNG!"
echo ""
echo "💡 Để xem dữ liệu phần trăm pin trên Serial Monitor:"
echo "   Cắm cổng USB Type-C và chạy: make monitor (hoặc mở Arduino Serial Monitor 115200 baud)"
