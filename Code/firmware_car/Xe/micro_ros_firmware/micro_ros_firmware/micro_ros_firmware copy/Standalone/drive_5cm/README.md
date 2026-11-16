# One-shot forward drive: 5 cm

The command-line firmware build defaults to this standalone mode (`DRIVE_5CM=1`).
It initializes and calibrates the IMU, waits another 3 seconds, then attempts one
50 mm forward drive. No micro-ROS Agent or keyboard command is needed. Keep the
robot stationary during calibration. Every power cycle/reset starts one new run.

Distance uses the existing 34 mm wheel radius and 900 encoder counts/revolution.
The left encoder is detected on connector 1 (PA0/PA1, TIM5) or connector 3
(PB6/PB7, TIM4). The right encoder uses connector 4 (PC6/PC7, TIM8). If neither
left connector produces feedback and the IMU initialized successfully, left
travel is estimated from right-wheel distance minus wheelbase times gyro heading;
`g_drive5cm_left_estimated=1` records this mode. Encoder balancing and gyro
feedback correct the heading. At the target, both motors are
braked for 150 ms, then PWM is turned off. Braking starts at 48 mm to allow the
approximately 2 mm stopping travel measured on this robot. Actual floor distance also depends on
wheel calibration and slip.

Missing right encoder feedback for 200 ms (or left feedback when there is no
usable IMU), more than 10 mm wheel-distance difference,
reverse encoder travel, excessive heading error, invalid sensor data or a 1.5 s
run timeout stop the attempt. A failure does not automatically retry. LED PC5
indicates success; PC1 indicates a failed attempt.

Build and flash this mode:

```sh
make build
./flash_firmware.sh Debug/micro_ros_firmware.bin
```

Restore the ROS/teleop build in a separate directory:

```sh
make -f firmware.mk firmware DRIVE_5CM=0 BUILD_DIR=build/ros
./flash_firmware.sh build/ros/micro_ros_firmware.bin
```

Use separate build directories when switching modes. The original CubeIDE entry
point remains in `Core/Src/main.c`; this standalone entry point is selected by
`firmware.mk`.

Host checks:

```sh
gcc -std=c11 -Wall -Wextra -Werror -IStandalone/drive_5cm \
  tests/test_drive_5cm.c Standalone/drive_5cm/controller.c -lm -o /tmp/test_drive_5cm
/tmp/test_drive_5cm
gcc -std=c11 -Wall -Wextra -Werror -IStandalone/drive_5cm \
  tests/test_drive_5cm_encoder.c Standalone/drive_5cm/encoder_selection.c \
  -o /tmp/test_drive_5cm_encoder
/tmp/test_drive_5cm_encoder
```

SWD diagnostics: `g_drive5cm_result` is 0 during preparation, 1 while running,
2 on completion, 3 for encoder stall, 4 for wheel mismatch, 5 for reversed
travel, 6 for invalid input, 7 for timeout, and 8 for heading error. The
`g_drive5cm_left_m`, `g_drive5cm_right_m`, `g_drive5cm_yaw_rad`,
`g_drive5cm_elapsed_ms`, `g_drive5cm_imu_ready`, and
`g_drive5cm_left_encoder_port` variables record the latest attempt.
