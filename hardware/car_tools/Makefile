# Run the vehicle commands from the bing workspace.
.DEFAULT_GOAL := help
FIRMWARE_DIR := $(abspath $(dir $(abspath $(lastword $(MAKEFILE_LIST))))../stm32_car_firmware)

.PHONY: help terminal terminal-build terminal-flash

terminal terminal-build terminal-flash:
	$(MAKE) -C "$(FIRMWARE_DIR)" $@

help:
	@echo "make terminal       : Điều khiển xe bằng phím mũi tên"
	@echo "make terminal-build : Biên dịch firmware gialong không micro-ROS"
	@echo "make terminal-flash : Biên dịch và nạp firmware qua ST-Link"
