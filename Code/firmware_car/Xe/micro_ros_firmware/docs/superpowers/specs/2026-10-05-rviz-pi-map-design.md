# RViz map view on the Raspberry Pi

> **Superseded:** The user requested restoring the HTML viewer workflow after
> RViz failed to authenticate with the Pi X server. `make terminal` serves the
> browser map again; this RViz design is retained as implementation history.

Date: 2026-10-05

## Goal

Running `make terminal` on the Raspberry Pi should keep the existing arrow-key
UART driving flow and open RViz on the Pi's graphical desktop. RViz displays the
live LiDAR scan, a 2D occupancy grid accumulated from scans, and the estimated
vehicle path. The browser page and HTTP server are no longer part of this
workflow.

The map remains an estimate, not scan-matched SLAM. The user previously chose
live LiDAR plus a path estimated from commands as the starting point. This
design carries that choice forward: it ports the occupancy-grid behavior
currently implemented in `lidar_view.html` and does not add loop closure or
scan matching.

## Current implementation and verified inputs

- `lidar_packets.py` decodes the observed YDLIDAR-family `AA 55` stream at
  115200 baud, checks packet checksums, and returns angle/range points. The
  exact LiDAR model is still unconfirmed.
- `lidar_viewer.py` owns the LiDAR serial port, combines each revolution with
  vehicle state, and currently serves state through a local HTTP server.
- `lidar_view.html` currently accumulates a 320 by 320 log-odds grid at
  0.04 m per cell using Bresenham rays. It projects each scan into a world
  frame using the estimated vehicle pose. Unknown cells are transparent,
  free cells are gray, and occupied cells are red.
- `command_path.py` integrates signed wheel target speeds using a 0.175 m
  wheelbase and firmware heading telemetry. The result can drift because the
  speeds are targets, the left encoder has previously produced no pulses, and
  the heading is gyro-integrated.
- The firmware's `$TEL` yaw value is already in radians: `GialongControl_GetYaw`
  integrates gyro Z in rad/s and the UART telemetry prints that value. The
  current `serial_keyboard.py` path converts it with `math.radians`, which
  incorrectly treats radians as degrees. The ROS path must pass radians through
  unchanged and cover this with a regression test.
- The Pi environment inspected for this design is Debian 11, ARM64. It has a
  Docker executable but the current sandbox cannot access the Docker socket;
  Docker is listed as a system group for the account. ROS 2 and RViz are not
  installed in `/opt/ros` or on `PATH`. An X11 socket and `.Xauthority` file
  exist on the host, although `DISPLAY` is unset in the current shell.

## Runtime architecture

Keep the vehicle controller on the host as the sole owner of the CH340 UART.
Run a new, short-lived ROS 2 Humble container on the same Pi for the LiDAR
reader, map publisher, and RViz process. Build it from the repository's
existing `ros:humble-ros-base` ARM64-compatible base and add RViz 2 plus the
needed Python serial dependency. Do not modify or restart the stopped ROS
containers and do not flash firmware.

The host controller forwards only fresh `$STATE` target speeds, fault, yaw in
radians, and host monotonic arrival time to a loopback UDP port. The container
uses host networking to receive those small read-only telemetry packets. The
ROS process owns the CP2102 LiDAR UART exclusively and reuses the existing
packet decoder. No ROS topic or socket can issue vehicle commands.

The container publishes:

| Topic | Type | Purpose |
| --- | --- | --- |
| `/scan` | `sensor_msgs/msg/LaserScan` | Current complete LiDAR revolution in the robot sensor frame |
| `/map` | `nav_msgs/msg/OccupancyGrid` | Persistent 2D occupancy estimate, 320 by 320 cells at 0.04 m resolution |
| `/path` | `nav_msgs/msg/Path` | Bounded estimated path from command integration |
| `/tf` | `tf2_msgs/msg/TFMessage` | Dynamic estimated `map` to `base_link` transform |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | Fixed `base_link` to `lidar_link` transform |

Use `map` as RViz's fixed frame. The RViz configuration shows Map, LaserScan,
Path, TF, and a top-down 2D view. The configured map size and cell resolution
match the current browser map. Its origin is (-6.4 m, -6.4 m) with zero yaw;
grid data is row-major with X increasing across columns and Y increasing across
rows. Unknown cells map to -1, free cells to 0, and occupied cells to 100 in
the ROS grid. Publish a fresh map after each completed revolution so RViz sees
updates and does not depend on a retained map sample. ROS message layouts and
RViz displays follow the ROS 2 Humble message definitions for `LaserScan`,
`OccupancyGrid`, and `Path`.

The estimated map pose uses command-integrated position and the firmware's
gyro-integrated yaw. Rebase the first usable IMU yaw to zero at session start;
include `imu_ready` in the local telemetry packet and fall back to wheel-target
angular velocity when the IMU is not ready. Correct the yaw unit conversion
before it enters the mapper. If state telemetry becomes stale or reports a
fault, stop integrating path movement; do not create a large pose jump after a
pause. The sensor-to-base transform defaults to zero translation and rotation
until a physical LiDAR offset is measured and configured.

## GUI and process lifecycle

`make terminal` checks Docker access, an active Pi display, X11 authorization,
and LiDAR/vehicle port separation before starting the vehicle controller. It
starts the ROS container as a managed child process without attaching the
container's stdin to the keyboard terminal. RViz opens on the Pi display while
the terminal remains available for arrow-key driving.

Pass the active `DISPLAY` and X11 authorization into the container, mount the
X11 socket, and pass through Pi graphics devices when present. Run the
container as the invoking host UID/GID and provide only the supplementary
device groups needed for LiDAR and graphics. Do not disable X server access
control globally. The launcher waits for ROS node and RViz startup readiness
before connecting the vehicle. If the command is launched without a usable Pi
display or Docker access, report the exact prerequisite and do not start
vehicle motion. If the LiDAR is missing, keep RViz open with an unknown map and
retry the configured/default CP2102 port once per second; the keyboard
controller remains available. Since Docker receives an explicit device mapping
at startup, a LiDAR plugged in later requires restarting `make terminal`. If
RViz/container startup itself fails, report the failure before connecting the
vehicle.

Q or Ctrl+C retains the existing vehicle STOP confirmation, then stops and
reaps the ROS container. Normal exit must leave no background container,
listener, or serial-port owner. The HTTP server, browser URL, and browser map
page are removed from the `make terminal` workflow. Battery voltage continues
to print in the terminal when a key is handled.

## Port and display configuration

Continue accepting `PORT` for the vehicle and `LIDAR_PORT` for the LiDAR. Use
the ROS Humble image already used by the repository's teleop container, and
accept optional `DISPLAY`/`XAUTHORITY` overrides for the container.
`VIEW_PORT` is retired because there is no HTTP service.
The default LiDAR selection remains the CP2102 `/dev/serial/by-id/` entry and
must continue to reject the CH340 vehicle path.

The expected use is a terminal opened in the Raspberry Pi desktop session so
that Docker can access that session's display. A headless SSH session without
X11 forwarding cannot open an RViz window on the Pi desktop and must fail with
a clear message. This design does not remotely start RViz on another computer.

## Failure handling and limitations

- An absent LiDAR reports disconnected in ROS logs/status while RViz remains
  open; it is never mistaken for the CH340 vehicle UART.
- A bad packet checksum is discarded. A stale scan is not accumulated as a
  new scan. The map is cleared at the next `make terminal` session start.
- A failed Docker build, missing image, unusable display, occupied UDP port,
  or ROS/RViz startup failure is reported before vehicle control begins.
- The occupancy grid is a projection of scans using estimated pose. It can
  smear, bend, or misalign when target speed differs from actual motion or the
  gyro heading drifts. RViz only visualizes these topics; RViz itself does not
  perform SLAM. Adding scan matching, loop closure, or a true odometry source
  requires a separate design.
- No ROS installation is made directly on Debian 11, and the existing
  micro-ROS firmware or its vehicle UART protocol is not changed.

## Validation

- Unit tests cover decoded scan ordering, invalid checksums, map ray updates,
  ROS grid cell ordering/unknown values, path staleness and bounded time steps,
  and yaw remaining in radians.
- ROS-enabled container tests verify `/scan`, `/map`, `/path`, and TF frame
  names/types and confirm an RViz config loads with those displays.
- A terminal integration test uses independent fake vehicle and LiDAR UARTs,
  confirms the browser server is not started, checks that Q sends STOP and
  stops the container, and covers no-display and container-startup failures.
- A read-only hardware run checks live LiDAR publication and map updates. No
  movement command is sent to the real vehicle during validation.

## References

- ROS 2 Humble `nav_msgs` message definitions:
  https://docs.ros.org/en/ros2_packages/humble/api/nav_msgs/index.html
- ROS 2 Humble `sensor_msgs` message definitions:
  https://docs.ros.org/en/ros2_packages/humble/api/sensor_msgs/index.html
- ROS 2 RViz user guide:
  https://docs.ros.org/en/humble/Tutorials/Intermediate/RViz/RViz-Main.html
