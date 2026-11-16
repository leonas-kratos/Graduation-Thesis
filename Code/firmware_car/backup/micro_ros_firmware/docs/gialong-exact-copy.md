# Original gialong import and subsequent vehicle adjustments

The original import below preserves the source algorithm. The later user-requested
output polarity/speed adjustment is recorded at the end.

The requested micro_ros_stm32cubemx_utils directory contains micro-ROS utilities,
not movement control. The actual algorithm is in its parent project's
Core/Src/project/ros/diff_drive_node.c (Ros_DiffDriveNode_StepControl).

Use that control function body verbatim in Standalone/gialong_control. Copy
gialong motor, encoder, IMU, battery, ICM20948 and kinematics sources/headers;
replace only the ROS Vector3 type with an equivalent local three-double type.
Retain original PID gains, fixed 0.18 correction limit, reverse branch,
0.20 rotation floor, curved-drive formula and original >500 ms timeout.
Remove the adaptive correction clamp, altered reverse sign, interlock and yaw
wrapping previously added in the leonas-derived controller by selecting this
separate controller. Do not edit the source gialong repository.

Replace ROS command receipt with the existing UART/arrow terminal transport.
Observer wrappers record motor targets for feedback and immediately delegate
to the copied motor driver; they do not change motor commands. HAL, RTOS startup
and the watchdog remain platform glue. The active build must not include ROS
headers, link libmicroros or run a ROS library dependency check.

- [x] Copy source and record hashes; test the verbatim body and runtime behavior.
- [x] Add startup/UART glue and a build mode with no ROS dependencies.
- [x] Run native/Python checks and build; independent final code review.
- [x] Flash idle firmware, verify terminal STOP and all PWM channels off.

Existing firmware and prior tests remain available in separate build modes.
GitNexus is unavailable; this implementation adds separate modules instead of
editing existing application functions. Only Makefile mode selection changes.

Verification (2026-10-04): 18 Python tests and 8 native C checks passed
(the C checks ran with ASan/UBSan). Source manifest hashes match all copied
files, parameters and the verbatim control body. A build with
LIBMICROROS_DIR=/tmp/absent-microros-library succeeded; ELF symbols, linker map
and compile dependencies contain no micro-ROS linkage/includes. Independent
review found the old leonas guide misleading; it now explicitly describes the
historical module and links the active gialong guide.

Flashed build/gialong/gialong_firmware.bin with OpenOCD: Verified OK.
UART check identified /dev/ttyUSB1 at 1500000 baud and confirmed STOP.
Interactive make terminal accepted Space/Q and confirmed STOP before exit.
Running-target register reads confirmed ready=1, mode=0, both targets=0 and
all six PWM compare registers=0. IMU is ready; left encoder still has no
pulses. Hardware checks used STOP only; arrow movement was tested against an
emulated serial device, not by driving the vehicle.

## Follow-up: reverse all directions and triple wheel speed (2026-10-04)

User reported all four arrow directions reversed on the vehicle and requested
triple wheel speed. Added motor_output.c, selected in place of historical
motor_observer.c. It scales angular wheel targets by 3 AFTER the untouched
controller (including its rotation floor), clamps to the original 265 RPM
limit and reverses both raw motor polarities. Default nominal straight target
is 0.36 m/s; default pivot wheel target is 0.60 m/s. STOP remains zero PWM.
Target telemetry records scaled/clamped logical direction; measured encoders
retain the source sign convention and need physical verification.

New real-controller/output integration test failed against the old adapter
then passed against the new adapter. Full suite: 18 Python tests +9 native C
executables passed (ASan/UBSan). Independent read-only review found no important
issue. Linker map selects only motor_output; source body/driver hashes remain
unchanged, and the build still has no micro-ROS linkage.

Flashed the updated BIN: OpenOCD Verified OK. UART --check and interactive
make terminal confirmed STOP, IMU ready, left encoder still without pulses.
Running-target reads after exit confirmed mode=0, targets=0 and all six PWM
registers=0. No movement command was sent on real hardware in this update.
