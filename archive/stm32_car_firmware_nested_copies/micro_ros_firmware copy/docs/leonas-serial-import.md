# Import leonas vehicle mechanisms

Source: /home/gialong-pi/uwb/uwb_robot_localization/leonas/firmware_serial.
Goal: use its UART DMA command, differential drive, heading PID and telemetry
mechanisms here, with the user's existing arrow/Space/Q terminal controls.

Motor/PWM calibration, GPIO, timers, UART, battery and encoder implementations
are byte-for-byte equivalent after newline normalization; reuse those files.
Add adapted modules in Standalone/serial_control without overwriting ROS or
the 5 cm entry point. Use USART1 PA9/PA10 at the donor's 1500000 baud.
Import CMD,VEL / CMD,STOP and $TEL / $IMU formats; add a versioned $STATE line
for identifying the vehicle and acknowledging applied commands.

Retain donor heading PID 1.80 / 0.40 / 0.08, integral clamp 0.3, differential
kinematics, rotation floor 0.20 m/s, 20 ms loop and 50 ms telemetry. Adapt PID
correction to the calibrated minimum wheel speed and correct the backward
steering sign. Boot stopped, expire commands at 500 ms, reject invalid numbers,
discard overlong frames through their delimiter, and retain a watchdog and
100 ms direction-change interlock.

Terminal: reuse the verified arrow decoder/650 ms key lease. Default linear
speed 0.12 m/s and turn input 1.2 rad/s; provide --speed/--turn within fixed limits.
Only send commands after recognizing this firmware's signature. Passive UART
auto detection must never write to a UWB port. A stale/restarting telemetry link
stops and exits. Space and Q send CMD,STOP. make terminal selects this UART client;
make terminal-swd retains the previous ST-Link client as a separate option.

- [x] Test parser, timeout, overflow and drive/PID/interlock behavior; implement.
- [x] Add UART-DMA task/telemetry and explicit serial build/flash mode.
- [x] Test serial client against pseudo-terminal firmware; implement client.
- [x] Build and run all native/Python tests; read-only review of the final change.
- [x] Flash stopped firmware, identify the actual UART, verify STOP and PWM=0.

GitNexus tools/index are absent. This change adds new modules and Makefile
recipes; existing application functions are not edited. Source folder stays
untouched. No commits or changes to unrelated user edits.

Verification: six native C suites pass with ASan/UBSan; 16 Python tests pass,
including an interactive subprocess receiving arrow/Space/Q events over a PTY
while its UART talks to a separate emulated firmware. Release sends STOP within
the key lease; stale/unknown links cannot command motion. Final firmware build:
RAM 37048 bytes, flash 70804 bytes. Flash returned Verified OK.

Hardware: auto detection identified /dev/ttyUSB1 (CH340) at 1500000 baud. IMU
ready; left encoder still reports no pulses. --check and make terminal followed
by Space/Q both confirmed STOP. Live SWD reads after exit show ready=1, mode=0,
left/right target=0, fault=0 and all six motor PWM channels=0. No physical
forward/backward/pivot motion was commanded in this import's hardware checks.

Review fixes: heading telemetry now continues on command timeout, angular limits
match the --turn flag (±3 rad/s), telemetry cadence averages 20 Hz, and the old
SWD guide/error messages point to terminal-swd-* build/flash targets. Existing
terminal_teleop.py changes are help strings only; direct AST caller review done
before editing (GitNexus unavailable).
