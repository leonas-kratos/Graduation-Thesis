# Terminal arrow control

Goal: drive the existing STM32 vehicle from a Linux terminal using its connected
ST-Link, without ROS or a new USB–UART cable.

Design: a separate standalone firmware consumes a sequenced SRAM mailbox over
SWD. It boots stopped. Commands are stop, forward, backward, left pivot and right
pivot; wheel speed is 0.12 m/s. Fresh commands expire after 300 ms. Direction
changes pass through a 100 ms motor-off interval. IMU corrects straight travel
when available; the missing left encoder is not presented as measured feedback.
An independent watchdog resets to stopped if the motor task hangs.
The input is one aligned 32-bit word: a 24-bit sequence and 8-bit direction,
published atomically. The client never writes before signature validation.

The Python client uses only the standard library, arm-none-eabi-nm and OpenOCD.
It attaches without resetting or halting, repeats commands every 50 ms, and stops
650 ms after the last arrow event (terminals do not provide key-release events).
Space stops immediately; Q/Ctrl+C exit with a stop and restore terminal settings.
OpenOCD binds only localhost, and only one driver is allowed per client port.

Implementation and verification:

- [x] Add and run controller tests for boot idle, all directions, stale sequence,
  timeout, invalid input, clock wrap, heading correction and reversal interlock.
- [x] Implement the standalone controller and main; add an explicit build mode
  in firmware.mk and build in build/terminal (keep the 5 cm binary separate).
- [x] Add client tests for split escape sequences, arrow repeat/release, unknown
  keys, Ctrl+C, mailbox publication, response framing and bounded failures.
- [x] Implement the client and document one-command usage and flash/restore.
- [x] Run the full available standalone test suite, compile firmware, then flash
  the idle terminal mode and verify live SWD commands and motor-off status.

Existing symbols remain unchanged: GitNexus impact tools are unavailable in this
session. New standalone sources replace the entry point only in this build mode.
No commits or worktree reset; preserve existing user modifications.

Verification: four native controller/integration executables pass with ASan/UBSan;
eight Python tests pass (local socket tests require execution outside sandbox).
Terminal firmware builds and flashes with Verified OK. Hardware --check confirms
STOP acknowledgement; interactive Space/Q exits successfully. Live SWD reads after
exit show ready=1, active_command=0, left/right setpoints=0 and all six driven PWM
channels=0. Live checks used only STOP; pivot/reverse behavior has unit coverage.
Fresh review found two issues, both fixed and re-reviewed: unvalidated cleanup
writes, and split command/sequence publication.
