# Compiler flags for STM32F446RET6 (used by micro-ROS library generator and Makefile)
CFLAGS += -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mthumb -O2 -DUSE_HAL_DRIVER -DSTM32F446xx
