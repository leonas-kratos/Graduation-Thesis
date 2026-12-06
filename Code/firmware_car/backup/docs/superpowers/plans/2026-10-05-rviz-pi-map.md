# RViz Pi Map Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Make `make terminal` run arrow-key control and open an RViz 2D scan, occupancy map, and estimated path on the Raspberry Pi desktop.

**Architecture:** Keep the vehicle UART controller on the Pi host and run a temporary ROS Humble container for the LiDAR reader, occupancy mapper, ROS publishers, and RViz. Send read-only vehicle telemetry to the container over loopback UDP; publish standard ROS scan, map, path, and TF messages. Remove the browser/HTTP view from this workflow.

**Tech Stack:** Python 3.9, ROS 2 Humble, rclpy, sensor_msgs, nav_msgs, tf2_ros, RViz 2, Docker, X11, unittest.

**Spec:** docs/superpowers/specs/2026-10-05-rviz-pi-map-design.md

## Global Constraints

- The host process is the only owner of the CH340 vehicle UART; the ROS container is the only owner of the CP2102 LiDAR UART.
- Preserve current `make terminal` key behavior, battery print behavior, motor timeout, and confirmed STOP on Q/Ctrl+C.
- The map stays 320x320 at 0.04 m/cell, origin (-6.4,-6.4,0), and uses unknown=-1, free=0, occupied=100.
- Pass telemetry only over loopback UDP; do not add any ROS or network path that sends vehicle commands.
- Use ROS Humble in an ephemeral ARM64 Docker container; run RViz on the invoking Pi X11 display without `xhost +` or host ROS installation.
- Pass firmware yaw through in radians; only integrate IMU yaw when `imu_ready` is true, rebased at session start.
- Do not restart stopped ROS containers, flash firmware, discard unrelated workspace changes, or commit while GitNexus `detect_changes()` is unavailable.

## Review Focus

- Missing or corrupt LiDAR data must not publish a plausible stale scan: Task 2 tests packet rejection, full-revolution boundaries, disconnect, and reconnection.
- Invalid OccupancyGrid row/column order would mirror or rotate the map: Task 1 pins known XY cells and unknown values.
- Firmware yaw is radians, not degrees: Task 4 asserts the transmitted value is unchanged and the first ready yaw becomes map yaw zero.
- No DISPLAY, invalid Xauthority, missing Docker access, or RViz startup failure must be detected before connecting the car: Task 3 tests each preflight/startup failure.
- Q/Ctrl+C must stop the vehicle before reaping the container and must not leave a Docker process: Task 4 uses a fake Docker executable and pseudo-terminal.

---

### Task 1: Extract the occupancy grid into a testable map core

**Files:** Create `occupancy_grid.py`; create `tests/test_occupancy_grid.py`.

**Interfaces:** `OccupancyGrid(width=320, height=320, resolution=0.04)`; `integrate_scan(pose, points)` updates log odds; `ros_data()` returns row-major signed values -1/0/100 and metadata; `clear()` resets all cells. Frame axes follow ROS X-forward, Y-left.

- [ ] Write tests `test_hit_marks_occupied_cell`, `test_ray_marks_free_cells`, `test_unknown_cells_remain_minus_one`, `test_map_data_is_row_major`, and `test_clear_resets_map` with literal expected cells.
- [ ] Run `python3 -m unittest discover -s tests -p test_occupancy_grid.py -v`; confirm import failure for the new module.
- [ ] Implement Bresenham ray updates and current grid parameters in `occupancy_grid.py`.
- [ ] Re-run the focused tests and confirm all pass.

### Task 2: Publish checked LiDAR scans, map, path, and TF from ROS

**Files:** Create `lidar_ros_node.py`; create `tests/test_lidar_ros_node.py` for dependency-free conversion helpers.

**Interfaces:** ROS node `LidarMapNode`; helper `assemble_scan(revolution_points, stamp, frame_id="lidar_link")` produces `LaserScan` fields from one complete revolution. Node subscribes to no control topics, receives JSON telemetry on loopback UDP port 18765, and publishes `/scan`, `/map`, `/path`, `/tf`, `/tf_static`.

- [ ] Write tests `test_scan_angles_and_ranges_follow_packet_order`, `test_incomplete_revolution_is_not_published`, `test_bad_checksum_never_reaches_scan`, `test_yaw_origin_is_zero`, and `test_stale_or_faulted_telemetry_stops_path`.
- [ ] Run the focused tests and confirm the expected missing-module/import failures.
- [ ] Implement serial reconnect and packet decoding using `lidar_packets.py`; publish one complete revolution at a time.
- [ ] Integrate each new scan into `OccupancyGrid`; publish path and dynamic `map -> base_link` transform from command position and normalized IMU yaw, falling back to differential target speed when IMU is not ready. Publish a fixed zero-offset `base_link -> lidar_link` transform.
- [ ] Run helper tests in the host Python environment. Add ROS message construction tests to the Humble container test command.

### Task 3: Build an X11-capable ROS container and RViz configuration

**Files:** Create `Dockerfile.rviz`; create `rviz/terminal_map.rviz`; create `rviz/container_session.py`.

**Interfaces:** Container supervisor starts `rviz2 -d /opt/agv/terminal_map.rviz` and the ROS node, checks both remain alive, exposes readiness through a host-mounted marker, and terminates both on signal. RViz uses fixed frame `map` and displays Map `/map`, LaserScan `/scan`, Path `/path`, TF, and a top-down 2D camera.

- [ ] Add a build check that installs `ros-humble-rviz2`, `ros-humble-tf2-ros`, `python3-serial`, and the source modules without changing the existing teleop image.
- [ ] Validate the RViz config loads using RViz's config parser in the container and includes exactly the specified topics and `map` fixed frame.
- [ ] Add container tests for ROS message imports and publisher construction; run them with ROS Humble.
- [ ] Confirm the container runs as the invoking UID/GID, receives only LiDAR/graphics device groups, and does not require disabling X server access control.

### Task 4: Replace the HTTP viewer with the managed RViz session

**Files:** Modify `terminal_session.py`, `serial_keyboard.py`, `Makefile`; remove `lidar_viewer.py` and `lidar_view.html`; replace `tests/test_lidar_viewer.py` with ROS core/launch coverage; create `tests/test_terminal_session.py` cases as needed.

**Interfaces:** `terminal_session.main(argv=None)` preflights display, Xauthority, Docker, UDP port, and port selection; starts the ROS container as a child with no terminal stdin; waits for readiness; invokes `serial_keyboard.main(..., event_sink=...)`; then closes the vehicle controller before stopping/reaping the container. `PORT`, `LIDAR_PORT`, `DISPLAY`, and `XAUTHORITY` remain configurable; `VIEW_PORT` is removed.

- [ ] Manually assess and report the blast radius of `serial_keyboard.main`, `terminal_session.main`, and Makefile `terminal` before editing existing symbols. Use GitNexus if available; otherwise use the already-approved manual call-site analysis.
- [ ] Write failing pseudo-terminal tests for yaw-in-radians and `imu_ready`, no-display/Docker preflight, readiness timeout, Q/STOP then container cleanup, and absence of an HTTP server.
- [ ] Run the focused integration tests to observe expected failures against the current browser launcher.
- [ ] Correct the `$TEL` yaw conversion, include `imu_ready` in the telemetry event, forward events by loopback UDP, replace HTTP process launch with the container supervisor, and update the Makefile target.
- [ ] Run all Python tests, py_compile, and whitespace checks. Keep prior serial key and STOP tests passing.

### Task 5: Document Pi desktop workflow and verify on hardware

**Files:** Update `README.md`; update `docs/superpowers/specs/2026-10-05-lidar-terminal-view-design.md` to mark the browser design superseded.

- [ ] Document first-run Docker image build, running `make terminal` from a Pi desktop terminal, X11 prerequisites, port overrides, ROS topics, and estimated-map limits.
- [ ] Run `docker build` and a ROS topic smoke test on ARM64 if Docker access and network are available; verify RViz opens on the Pi desktop.
- [ ] Run `make terminal` with fake vehicle/LiDAR UARTs and verify RViz process cleanup and STOP behavior without sending motion commands to the real vehicle.
- [ ] Perform a passive LiDAR check and verify `/scan` and `/map` update in RViz; do not send movement commands to the real vehicle during this check.
- [ ] Review the final diff against the RViz spec and preserve unrelated working-tree changes.
