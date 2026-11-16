# ==============================================================================
# Makefile biên dịch Firmware micro-ROS cho STM32F446RET6
# Toolchain: arm-none-eabi-gcc
# ==============================================================================

TARGET ?= micro_ros_firmware
BUILD_DIR ?= Debug
# Default requested mode: move forward 50 mm once after each boot/reset.
# Restore ROS/teleop firmware with DRIVE_5CM=0 and a separate BUILD_DIR.
DRIVE_5CM ?= 1
# Explicit terminal mode takes precedence; use BUILD_DIR=build/terminal.
TERMINAL_CONTROL ?= 0
# UART-DMA/PID terminal mode imported from leonas; separate build directory.
SERIAL_CONTROL ?= 0
# Exact gialong motion controller with ROS removed; use build/gialong.
GIALONG_CONTROL ?= 0
LIBMICROROS_DIR = micro_ros_stm32cubemx_utils/microros_static_library_ide/libmicroros
LIBMICROROS = $(LIBMICROROS_DIR)/libmicroros.a

# 1. Toolchain
PREFIX = arm-none-eabi-
CC = $(PREFIX)gcc
AS = $(PREFIX)gcc -x assembler-with-cpp
CP = $(PREFIX)objcopy
SZ = $(PREFIX)size
HEX = $(CP) -O ihex
BIN = $(CP) -O binary -S

# 2. MCU & Architecture Flags
CPU = -mcpu=cortex-m4
FPU = -mfpu=fpv4-sp-d16
FLOAT-ABI = -mfloat-abi=hard
MCU = $(CPU) -mthumb $(FPU) $(FLOAT-ABI)

# 3. Macro Definitions (-D)
C_DEFS = \
-DDEBUG \
-DUSE_HAL_DRIVER \
-DSTM32F446xx

# 4. Include Paths (-I)
C_INCLUDES = \
-ICore/Inc \
-I$(LIBMICROROS_DIR)/include \
-IDrivers/STM32F4xx_HAL_Driver/Inc \
-IDrivers/STM32F4xx_HAL_Driver/Inc/Legacy \
-IDrivers/CMSIS/Device/ST/STM32F4xx/Include \
-IDrivers/CMSIS/Include \
-IMiddlewares/Third_Party/FreeRTOS/Source/include \
-IMiddlewares/Third_Party/FreeRTOS/Source/CMSIS_RTOS_V2 \
-IMiddlewares/Third_Party/FreeRTOS/Source/portable/GCC/ARM_CM4F \
-IUSB_DEVICE/App \
-IUSB_DEVICE/Target \
-IMiddlewares/ST/STM32_USB_Device_Library/Core/Inc \
-IMiddlewares/ST/STM32_USB_Device_Library/Class/CDC/Inc

# 5. Compiler Flags
OPT = -O2
CFLAGS = $(MCU) $(C_DEFS) $(C_INCLUDES) $(OPT) -Wall -fdata-sections -ffunction-sections
CFLAGS += -MMD -MP -MF"$(@:%.o=%.d)" -std=gnu17

ASFLAGS = $(MCU) $(C_DEFS) $(C_INCLUDES) $(OPT) -Wall -fdata-sections -ffunction-sections

# 6. Linker Configuration
LDSCRIPT = STM32F446RETX_FLASH.ld
LIBDIR = -L$(LIBMICROROS_DIR)
LIBS = -Wl,--start-group -lmicroros -lc -lm -lnosys -Wl,--end-group
LDFLAGS = $(MCU) -specs=nano.specs -T$(LDSCRIPT) $(LIBDIR) $(LIBS) \
          -Wl,-Map=$(BUILD_DIR)/$(TARGET).map,--cref -Wl,--gc-sections -Wl,--print-memory-usage

# 7. Source Files Discovery
FIRMWARE_DEPS = check-libmicroros
C_SOURCES = \
$(shell find Core/Src -name "*.c") \
$(shell find Drivers/STM32F4xx_HAL_Driver/Src -name "*.c") \
$(shell find Middlewares/Third_Party/FreeRTOS/Source -name "*.c" ! -path "*/portable/*") \
Middlewares/Third_Party/FreeRTOS/Source/portable/GCC/ARM_CM4F/port.c \
Middlewares/Third_Party/FreeRTOS/Source/portable/MemMang/heap_4.c \
$(shell find USB_DEVICE -name "*.c") \
$(shell find Middlewares/ST/STM32_USB_Device_Library -name "*.c")

ifeq ($(GIALONG_CONTROL),1)
FIRMWARE_DEPS =
C_INCLUDES := -IStandalone/gialong_control/Inc $(filter-out -I$(LIBMICROROS_DIR)/include,$(C_INCLUDES))
LIBDIR =
LIBS = -Wl,--start-group -lc -lm -lnosys -Wl,--end-group
C_SOURCES := $(filter-out Core/Src/main.c Core/Src/freertos.c \
Core/Src/project/%,$(C_SOURCES))
C_SOURCES += Standalone/gialong_control/main.c \
$(filter-out Standalone/gialong_control/Src/motor_observer.c,$(shell find Standalone/gialong_control/Src -name "*.c")) \
Standalone/serial_control/protocol.c
LDFLAGS += -u _printf_float
else ifeq ($(SERIAL_CONTROL),1)
C_SOURCES := $(filter-out Core/Src/main.c Core/Src/freertos.c \
Core/Src/project/task/% Core/Src/project/ros/% Core/Src/project/uros/% \
Core/Src/project/utility.c,$(C_SOURCES))
C_SOURCES += Standalone/serial_control/main.c Standalone/serial_control/protocol.c \
Standalone/serial_control/drive.c Standalone/drive_5cm/encoder_selection.c
LDFLAGS += -u _printf_float
else ifeq ($(TERMINAL_CONTROL),1)
C_SOURCES := $(filter-out Core/Src/main.c Core/Src/freertos.c \
Core/Src/project/task/% Core/Src/project/ros/% Core/Src/project/uros/% \
Core/Src/project/utility.c,$(C_SOURCES))
C_SOURCES += Standalone/terminal_control/main.c Standalone/terminal_control/control.c
else ifeq ($(DRIVE_5CM),1)
C_SOURCES := $(filter-out Core/Src/main.c Core/Src/freertos.c \
Core/Src/project/task/% Core/Src/project/ros/% Core/Src/project/uros/% \
Core/Src/project/utility.c,$(C_SOURCES))
C_SOURCES += Standalone/drive_5cm/main.c Standalone/drive_5cm/controller.c \
Standalone/drive_5cm/encoder_selection.c
endif

ASM_SOURCES = \
Core/Startup/startup_stm32f446retx.s

# 8. Object Files (Preserve sub-paths to avoid name collisions)
OBJECTS = $(C_SOURCES:%.c=$(BUILD_DIR)/%.o)
OBJECTS += $(ASM_SOURCES:%.s=$(BUILD_DIR)/%.o)

# Consume compiler-generated header dependencies so cached objects rebuild when
# a shared motor or controller header changes.
-include $(OBJECTS:.o=.d)

.PHONY: firmware check-libmicroros clean-firmware

firmware: $(FIRMWARE_DEPS) $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).bin $(BUILD_DIR)/$(TARGET).hex
	@echo ""
	@echo "=========================================================="
	@echo "🎉 BIÊN DỊCH FIRMWARE THÀNH CÔNG!"
	@echo "   ELF: $(BUILD_DIR)/$(TARGET).elf"
	@echo "   BIN: $(BUILD_DIR)/$(TARGET).bin"
	@echo "=========================================================="

check-libmicroros:
	@if [ ! -f "$(LIBMICROROS)" ] || [ ! -f "$(LIBMICROROS_DIR)/include/rcl/node.h" ]; then \
		echo "=========================================================="; \
		echo "⚠️  Chưa tìm thấy đầy đủ thư viện micro-ROS (libmicroros.a hoặc include/rcl)!"; \
		echo "   Đang tự động khởi chạy Docker để tạo libmicroros.a..."; \
		echo "=========================================================="; \
		$(MAKE) build-libmicroros; \
	fi

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	@echo "CC  $<"
	@$(CC) -c $(CFLAGS) $< -o $@

$(BUILD_DIR)/%.o: %.s
	@mkdir -p $(dir $@)
	@echo "AS  $<"
	@$(AS) -c $(ASFLAGS) $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS)
	@echo "LINK $@"
	@$(CC) $(OBJECTS) $(LDFLAGS) -o $@
	@$(SZ) $@

$(BUILD_DIR)/%.hex: $(BUILD_DIR)/%.elf
	@$(HEX) $< $@

$(BUILD_DIR)/%.bin: $(BUILD_DIR)/%.elf
	@$(BIN) $< $@

clean-firmware:
	@echo "Dọn dẹp thư mục $(BUILD_DIR)..."
	@rm -rf $(BUILD_DIR)
	@echo "Hoàn tất!"
