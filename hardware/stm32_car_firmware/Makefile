# ==============================================================================
# Makefile điều khiển toàn bộ Firmware cho AGV STM32F446RE (micro-ROS & Arduino)
# ==============================================================================

.PHONY: all help build build-firmware flash flash-firmware flash-microros flash-arduino build-arduino monitor agent teleop build-libmicroros clean-firmware clean

all: help

# Exact gialong motion control, with micro-ROS replaced by arrow-key UART.
.PHONY: terminal-build terminal-flash terminal terminal-web terminal-swd-build terminal-swd-flash terminal-swd
terminal-build:
	$(MAKE) -f firmware.mk firmware GIALONG_CONTROL=1 BUILD_DIR=build/gialong TARGET=gialong_firmware

terminal-flash: terminal-build
	openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
		-c "program build/gialong/gialong_firmware.bin verify reset exit 0x08000000"

terminal:
	python3 terminal_ros.py $(if $(LIDAR_PORT),--lidar-port $(LIDAR_PORT)) $(if $(PORT),--port $(PORT))

# Browser LiDAR viewer + UART keyboard control (shares serial_keyboard turn settings).
terminal-web:
	python3 terminal_session.py $(if $(LIDAR_PORT),--lidar-port $(LIDAR_PORT)) $(if $(VIEW_PORT),--view-port $(VIEW_PORT)) $(if $(PORT),--port $(PORT))

terminal-swd-build:
	$(MAKE) -f firmware.mk firmware TERMINAL_CONTROL=1 BUILD_DIR=build/terminal

terminal-swd-flash: terminal-swd-build
	openocd -f interface/stlink.cfg -f target/stm32f4x.cfg \
		-c "program build/terminal/micro_ros_firmware.bin verify reset exit 0x08000000"

terminal-swd:
	python3 terminal_teleop.py

# 1. Biên dịch Firmware micro-ROS gốc cho STM32F446RET6
build: build-firmware

build-firmware:
	$(MAKE) -f firmware.mk firmware

clean-firmware:
	$(MAKE) -f firmware.mk clean-firmware

clean: clean-firmware
	$(MAKE) -C arduino/battery_monitor clean

# 2. Nạp Firmware micro-ROS gốc của Robot AGV (tự động build nếu chưa có file .elf)
flash-firmware:
	@if [ ! -f "Debug/micro_ros_firmware.elf" ] && [ ! -f "Debug/micro_ros.elf" ] && [ ! -f "build/micro_ros_firmware.bin" ]; then \
		echo "=========================================================="; \
		echo "ℹ️  Chưa có file nhị phân. Đang tự động build firmware..."; \
		echo "=========================================================="; \
		$(MAKE) build-firmware; \
	fi
	@./flash_firmware.sh

flash-microros: flash-firmware

# 3. Nạp và biên dịch Firmware Arduino đo dung lượng pin (5 LED)
flash-arduino:
	$(MAKE) -C arduino/battery_monitor flash

build-arduino:
	$(MAKE) -C arduino/battery_monitor build

# 4. Mở Serial Monitor xem dữ liệu Arduino
monitor:
	$(MAKE) -C arduino/battery_monitor monitor

# 5. Phím tắt khởi chạy micro-ROS Agent và Teleop
agent:
	@if [ -f "./start_agent.sh" ]; then \
		chmod +x ./start_agent.sh 2>/dev/null || true; \
		./start_agent.sh $(PORT) $(BAUD); \
	elif command -v docker >/dev/null 2>&1; then \
		CH340="$$(ls /dev/serial/by-id/*1a86* 2>/dev/null | head -n 1 || true)"; \
		if [ -n "$$CH340" ] && [ -e "$$CH340" ]; then P="$$(readlink -f "$$CH340")"; \
		elif ls /dev/ttyACM* >/dev/null 2>&1; then P="$$(ls /dev/ttyACM* 2>/dev/null | head -n 1)"; \
		else P="$$(ls /dev/ttyUSB* 2>/dev/null | head -n 1 || echo '/dev/ttyUSB0')"; fi; \
		P="$${PORT:-$$P}"; \
		B="$${BAUD:-1500000}"; \
		echo "======================================================"; \
		echo "  KHỞI ĐỘNG MICRO-ROS AGENT QUA DOCKER"; \
		echo "  Cổng Serial : $$P"; \
		echo "  Tốc độ Baud : $$B bps"; \
		echo "======================================================"; \
		chmod 666 "$$P" 2>/dev/null || sudo -n chmod 666 "$$P" 2>/dev/null || true; \
		docker run -it --rm --net=host -v /dev:/dev --privileged \
			microros/micro-ros-agent:$${ROS_DISTRO:-humble} serial --dev "$$P" -b "$$B"; \
	else \
		echo "❌ Lỗi: Không tìm thấy file start_agent.sh và không có Docker!"; \
		echo "   Vui lòng chạy: git pull và ./setup_environment.sh"; \
		exit 1; \
	fi

teleop:
	@if [ -f "./start_teleop.sh" ]; then \
		chmod +x ./start_teleop.sh 2>/dev/null || true; \
		./start_teleop.sh; \
	elif command -v ros2 >/dev/null 2>&1 && ros2 pkg list 2>/dev/null | grep -q "teleop_twist_keyboard"; then \
		ros2 run teleop_twist_keyboard teleop_twist_keyboard; \
	elif command -v docker >/dev/null 2>&1; then \
		D="$${ROS_DISTRO:-humble}"; \
		if ! docker image inspect agv-teleop >/dev/null 2>&1; then \
			echo "🔧 Đang khởi tạo image agv-teleop cho $$(uname -m)..."; \
			if [ -f "Dockerfile.teleop" ]; then \
				docker build -t agv-teleop -f Dockerfile.teleop .; \
			else \
				printf "FROM ros:%s-ros-base\nRUN apt-get update && apt-get install -y --no-install-recommends ros-%s-teleop-twist-keyboard && rm -rf /var/lib/apt/lists/*\nCMD [\"ros2\", \"run\", \"teleop_twist_keyboard\", \"teleop_twist_keyboard\"]\n" "$$D" "$$D" | docker build -t agv-teleop -; \
			fi; \
		fi; \
		docker run -it --rm --net=host agv-teleop; \
	else \
		echo "❌ Lỗi: Không tìm thấy start_teleop.sh và chưa cài gói teleop!"; \
		exit 1; \
	fi

# 6. Sinh thư viện tĩnh micro-ROS bằng Docker (nếu cần build từ đầu)
build-libmicroros:
	@echo "Đang tải và chạy Docker build libmicroros.a (distro: $${ROS_DISTRO:-humble})..."
	docker run --rm \
		-v $(CURDIR):/project \
		--env MICROROS_LIBRARY_FOLDER=micro_ros_stm32cubemx_utils/microros_static_library_ide \
		microros/micro_ros_static_library_builder:$${ROS_DISTRO:-humble}

help:
	@echo "======================================================================"
	@echo "  HỆ THỐNG ĐIỀU KHIỂN VÀ NẠP FIRMWARE AGV STM32F446RE"
	@echo "======================================================================"
	@echo "1. Biên dịch & Nạp Firmware micro-ROS (STM32):"
	@echo "  make build            : Biên dịch firmware micro-ROS chính (arm-none-eabi-gcc)"
	@echo "  make flash-firmware   : Tự động build và nạp firmware micro-ROS qua ST-Link"
	@echo "  make clean-firmware   : Xóa các file build trong Debug/"
	@echo ""
	@echo "2. Module Arduino đo pin (5 LED):"
	@echo "  make build-arduino    : Biên dịch sketch Arduino đo pin"
	@echo "  make flash-arduino    : Nạp firmware Arduino vào STM32 qua ST-Link"
	@echo "  make monitor          : Mở Serial Monitor xem điện áp & % pin (Arduino)"
	@echo ""
	@echo "3. Chạy hệ thống ROS 2:"
	@echo "  make agent            : Khởi chạy micro-ROS Agent (tốc độ 1.5 Mbps)"
	@echo "  make teleop           : Mở bàn phím lái robot"
	@echo ""
	@echo "4. Cấu hình nâng cao:"
	@echo "  make build-libmicroros: Sinh thư viện libmicroros.a bằng Docker"
	@echo "======================================================================"
