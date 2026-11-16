# Makefile for AGV Battery Monitor (STM32F446RET6)
# Compiler: arduino-cli
# Programmer: st-flash (ST-Link V2)

SKETCH_NAME  := battery_monitor
SKETCH_DIR   := .
BUILD_DIR    := $(SKETCH_DIR)/build
BIN_FILE     := $(BUILD_DIR)/$(SKETCH_NAME).ino.bin

ARDUINO_CLI  := $(shell which arduino-cli 2>/dev/null || if [ -x $$HOME/bin/arduino-cli ]; then echo $$HOME/bin/arduino-cli; elif [ -x $$HOME/.local/bin/arduino-cli ]; then echo $$HOME/.local/bin/arduino-cli; else echo "arduino-cli"; fi)
FQBN         := STMicroelectronics:stm32:GenF4:pnum=GENERIC_F446RETX,xserial=generic,usb=none

FLASH_TOOL   := $(shell which st-flash 2>/dev/null || echo "st-flash")
FLASH_ADDR   := 0x08000000

# Cổng Serial cho chip CH340E
SERIAL_PORT  ?= $(shell ls /dev/ttyUSB* 2>/dev/null | head -n 1 || echo "/dev/ttyUSB0")
BAUD_RATE    ?= 115200

.PHONY: all build flash compile clean monitor help

all: build

build: compile

compile:
	@echo "=========================================================="
	@echo "  Bien dich Arduino Sketch cho STM32F446RET6..."
	@echo "=========================================================="
	mkdir -p $(BUILD_DIR)
	$(ARDUINO_CLI) compile --fqbn $(FQBN) --output-dir $(BUILD_DIR) $(SKETCH_DIR)
	@echo "-> Bien dich thanh cong! File bin: $(BIN_FILE)"

flash: compile
	@echo "=========================================================="
	@echo "  Nap firmware vao STM32F446 qua ST-Link (st-flash)..."
	@echo "=========================================================="
	@if [ ! -f $(BIN_FILE) ]; then \
		echo "Loi: Khong tim thay file $(BIN_FILE)"; exit 1; \
	fi
	$(FLASH_TOOL) --reset write $(BIN_FILE) $(FLASH_ADDR)
	@echo "-> Nap firmware thanh cong va da Reset chip!"

monitor:
	@echo "=========================================================="
	@echo "  Mo Serial Monitor tai $(SERIAL_PORT) (Baud: $(BAUD_RATE))..."
	@echo "  (Nhan Ctrl+C de thoat)"
	@echo "=========================================================="
	@if command -v minicom >/dev/null 2>&1; then \
		minicom -D $(SERIAL_PORT) -b $(BAUD_RATE); \
	elif python3 -m serial.tools.miniterm --help >/dev/null 2>&1; then \
		python3 -m serial.tools.miniterm $(SERIAL_PORT) $(BAUD_RATE); \
	else \
		$(ARDUINO_CLI) monitor -p $(SERIAL_PORT) -c baudrate=$(BAUD_RATE); \
	fi

clean:
	@echo "Xoa thu muc build..."
	rm -rf $(BUILD_DIR)
	@echo "Hoan tat!"

help:
	@echo "Cac lenh kha dung:"
	@echo "  make          : Bien dich sketch"
	@echo "  make flash    : Bien dich va nap vao STM32 qua ST-Link"
	@echo "  make monitor  : Mo Serial Monitor doc dien ap va % pin"
	@echo "  make clean    : Xoa cac file build"
