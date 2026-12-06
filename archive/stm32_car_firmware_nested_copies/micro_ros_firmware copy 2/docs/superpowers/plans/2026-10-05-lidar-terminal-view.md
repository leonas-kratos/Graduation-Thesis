# LiDAR Terminal View Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Make make terminal start a live 2D LiDAR browser view and show a path estimated from the firmware's wheel targets while preserving arrow-key driving.

**Architecture:** A launcher runs the existing terminal controller and one viewer child process. The controller owns the CH340 vehicle port and sends fresh state events over a bounded local queue; the viewer owns the CP2102 LiDAR port, decodes scans, integrates target speeds, and serves a read-only browser page.

**Tech Stack:** Python 3.9 standard library, pyserial, HTML Canvas, JavaScript, unittest, pseudo-terminals.

**Spec:** docs/superpowers/specs/2026-10-05-lidar-terminal-view-design.md

## Global Constraints

- Vehicle serial: CH340 at 1,500,000 baud; LiDAR serial: CP2102 at 115,200 baud. Never open one port from both processes.
- Prefer the observed CP2102 /dev/serial/by-id symlink; allow LIDAR_PORT and VIEW_PORT overrides. Default HTTP port is 8765.
- Use the validated YDLIDAR AA 55 packet format with two-byte distance samples and checksum; do not claim an exact model.
- The path uses signed logical wheel targets after firmware gain/clamp, wheelbase 0.175 m, and monotonic timestamps. It is labeled an estimate, never odometry or a SLAM map.
- Keep the browser read-only and the IPC channel local. Q/Ctrl+C must preserve the vehicle STOP confirmation and stop the viewer.
- Do not restart the stopped ROS containers or flash firmware. Respect existing uncommitted work.
- Before modifying any existing symbol, run GitNexus impact if available; the user has authorized manual impact analysis when GitNexus is unavailable. Do not commit until AGENTS.md's detect_changes gate can run.

## Review Focus

- Serial noise or split packets must not produce a plausible false scan: Task 1 tests resynchronization and checksum rejection.
- USB numbering changes must not select the vehicle port as LiDAR: Task 3 tests CP2102-only selection and explicit-port validation.
- Lost vehicle events or a long host pause must not draw a false path jump: Task 2 tests stale input and bounded elapsed time.
- LiDAR stops streaming while the browser stays open: Task 3 tests stale status and old scan suppression.
- Viewer startup or shutdown fails: Task 4 tests clear errors, no orphan process, and vehicle STOP on Q/Ctrl+C.

---

### Task 1: Decode the observed LiDAR stream

**Files:** Create lidar_packets.py; create tests/test_lidar_packets.py.

**Interfaces:** Produce ScanPacket(points: tuple of (angle_degrees, distance_meters), start: bool, scan_hz: Optional[float]) and YdPacketDecoder.feed(data: bytes) -> list[ScanPacket]. Angles use the sensor's local frame. Packet bounds are 1-80 samples and two bytes per sample.

- [ ] Step 1: Write tests for a valid captured-format packet, checksum corruption, a split packet, junk before a header, angle wrap at 360 degrees, and zero-distance filtering.
- [ ] Step 2: Run python3 -m unittest tests/test_lidar_packets.py -v; expect failures from missing decoder.
- [ ] Step 3: Implement the streaming decoder using the vendor's PH/CT/LSN/FSA/LSA/CS layout, XOR checksum, distance divided by four millimeters, and angular correction for triangular LiDAR.
- [ ] Step 4: Run the same command; expect all decoder tests to pass. Compare at least one read-only hardware sample against the decoder.

### Task 2: Estimate the path from motor targets

**Files:** Create command_path.py; create tests/test_command_path.py.

**Interfaces:** Produce Pose(x_m: float, y_m: float, yaw_rad: float) and CommandPath.update(timestamp: float, left_m_s: float, right_m_s: float, fault: int) -> Pose. CommandPath.snapshot(now: float) returns bounded path points and stale status. Wheelbase is 0.175 m; telemetry older than 0.5 s is stale; integration dt is capped at 0.2 s.

- [ ] Step 1: Write tests for forward, reverse, in-place left/right rotation, fault/STOP, a gap over 0.5 s, a gap between 0.2 and 0.5 s, and a bounded path history.
- [ ] Step 2: Run python3 -m unittest tests/test_command_path.py -v; expect failures from missing estimator.
- [ ] Step 3: Integrate target speeds by v=(left+right)/2 and omega=(right-left)/0.175 with monotonic time; append path only for finite, fresh inputs.
- [ ] Step 4: Run the same command; expect all path tests to pass.

### Task 3: Serve one live 2D browser view

**Files:** Create lidar_viewer.py and lidar_view.html; create tests/test_lidar_viewer.py.

**Interfaces:** Produce run_viewer(lidar_port: str, view_port: int, event_queue, ready_pipe) -> int. It consumes state events with timestamp, left, right, fault, and battery fields. HTTP GET / returns the page; GET /api/state returns JSON with scan points, scan age/status, point rate, path, pose, and battery. The page draws current scan and estimated path in two panels.

- [ ] Step 1: Write tests with a fake serial stream and queue for live scan JSON, invalid packet rejection, a scan older than 1 s, LiDAR disconnection, rejection of the CH340 vehicle port, viewer port failure, and no POST/control route.
- [ ] Step 2: Run python3 -m unittest tests/test_lidar_viewer.py -v; expect failures from missing viewer.
- [ ] Step 3: Implement CP2102 by-id selection with an explicit LIDAR_PORT override, reject the CH340 by-id path as LiDAR, keep a reader thread and read-only HTTP server bound to 0.0.0.0, and deliver readiness or HTTP startup error through ready_pipe. A missing LiDAR leaves the page available with disconnected status.
- [ ] Step 4: Implement lidar_view.html Canvas rendering and polling at 10 Hz; visibly label the path as estimated and show scan age, point rate, connection state, and battery.
- [ ] Step 5: Run the same test command; expect all viewer tests to pass. Inspect a mock-data render where a browser is available.

### Task 4: Launch and clean up the integrated session

**Files:** Create terminal_session.py; modify serial_keyboard.py main only; modify Makefile terminal target; create tests/test_terminal_session.py; update README.md.

**Interfaces:** terminal_session.main(argv: Optional[list[str]] = None) -> int starts one viewer process with a bounded multiprocessing queue, then calls serial_keyboard.main(argv=argv, event_sink=callback). The callback receives only fresh vehicle states and never blocks the control loop. Existing direct serial_keyboard.py use and --check remain usable.

- [ ] Step 1: Manually report the impact of serial_keyboard.main and the Makefile terminal target before editing; use GitNexus impact if it becomes available.
- [ ] Step 2: Write a pseudo-terminal integration test with independent vehicle and LiDAR fakes: make terminal starts both, prints a browser URL, updates scan/path JSON from a command, and Q sends STOP and reaps the viewer. Add cases for an absent LiDAR, HTTP startup failure, and interrupted shutdown.
- [ ] Step 3: Run python3 -m unittest tests/test_terminal_session.py -v; expect the new cases to fail.
- [ ] Step 4: Implement the launcher, nonblocking event callback, fresh-state publication, PORT/LIDAR_PORT/VIEW_PORT forwarding, and process cleanup. Keep the existing terminal command's motor timeout and STOP handling intact.
- [ ] Step 5: Run python3 -m unittest discover -s tests -p 'test*.py' -v; expect all Python tests to pass. Run py_compile and git diff --check on changed files.
- [ ] Step 6: Run make terminal with pseudo-terminals and verify the page, scan, path, Q/STOP, and viewer exit. Then perform a read-only live LiDAR check on the CP2102 port; do not send a motor movement command during hardware verification.
- [ ] Step 7: Update README.md with the browser URL workflow, exact port overrides, and the distinction between estimated path and SLAM. Review the resulting diff against the spec and existing uncommitted changes.

## Handoff

The implementation method is not yet selected. No commits are planned while GitNexus detect_changes is unavailable; AGENTS.md requires that check before committing.
