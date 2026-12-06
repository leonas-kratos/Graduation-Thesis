# LiDAR 2D view alongside terminal driving

> **Restored:** On 2026-10-05 the user requested returning to the browser/HTTP
> viewer after RViz could not authenticate with the Pi X server. `make terminal`
> again serves the browser map.

Date: 2026-10-05

## Goal and scope

Running `make terminal` keeps the existing arrow-key UART driving flow and starts
one additional LiDAR viewer process. A browser page shows the newest 360-degree
2D scan and a path estimated from the wheel targets reported by the firmware.
The page is read-only. This first stage is live scan visualization plus command
dead reckoning, not a scan-matched SLAM map or a measurement of actual travel.

The user opens the URL printed by `make terminal` in a browser on the same
network. The host is headless (`DISPLAY` is unset), so starting a desktop GUI on
the host is not part of this design. Exiting the driving session also stops the
viewer. The existing ROS containers remain stopped.

## Verified inputs

- Vehicle: CH340 `/dev/ttyUSB1`, 1,500,000 baud, currently owned only by
  `serial_keyboard.py`. `$STATE` contains signed logical left/right wheel target
  speeds after the firmware's speed gain and clamp. `$TEL` contains battery and
  heading. The firmware currently sends these about every 50 ms.
- LiDAR: CP2102 `/dev/ttyUSB0`, 115,200 baud. A passive read yielded repeated
  `AA 55` scan packets; 52 packets (1,566 points) passed the YDLIDAR checksum
  in a short sample. The photos show a round scanner but no readable model
  label. The implementation will validate the observed YDLIDAR packet format
  rather than assert an exact model. The two USB serial devices can be selected
  by their `/dev/serial/by-id/` paths to avoid numbering changes.
- Left encoder was previously observed without pulses, and the physical sign
  of encoder telemetry has not been validated. The path therefore uses target
  speeds and is visibly labeled an estimate.

## Process and data flow

`make terminal` starts a small session launcher. The launcher starts a viewer
child process and then runs the existing terminal controller. The controller
remains the sole owner of the vehicle UART; the viewer remains the sole owner
of the LiDAR UART. The controller sends fresh `$STATE` target values, their
arrival timestamps, and the latest `$TEL` battery voltage to the viewer through
a local-only IPC channel. The viewer never sends motor commands. The launcher
forwards interruption, waits for both
children, and closes the viewer when driving ends; the controller's existing
STOP confirmation and firmware timeout remain in charge of stopping the car.

The viewer reads and checks LiDAR packets, groups valid points into the most
recent revolution, and maintains a timestamp for the last complete scan. It
serves a read-only page and a small state endpoint. The page polls for updates
and draws two panels in one browser tab: current local scan centered on the
robot, and estimated path with current pose and heading. It also shows packet
or point rate, scan age, connection state, and the most recent battery voltage
when available. A stale or disconnected LiDAR is shown explicitly instead of
leaving an old scan looking live.

The path integrates the firmware's target wheel speeds over monotonic elapsed
time using wheelbase 0.175 m: `v=(left+right)/2` and
`omega=(right-left)/0.175`. It stops extending the path when target telemetry
is stale or the firmware reports STOP/fault. Time steps are bounded so a pause
or reconnect does not draw a large false jump. The page labels the trace
"Đường ước tính từ lệnh" and never treats it as measured odometry. A future
SLAM stage can replace this pose source with scan matching/odometry.

## User flow and configuration

The terminal prints a browser URL when the viewer is ready. The viewer listens
on a configurable port (default 8765) and exposes only read-only data; the
command/event channel binds to loopback. The URL uses a reachable host address
for LAN viewing. `make terminal` continues to accept `PORT` for the vehicle;
new optional `LIDAR_PORT` and `VIEW_PORT` settings select the LiDAR port and
viewer port. The default LiDAR selection prefers the observed CP2102 by-id
symlink and verifies YDLIDAR packet checksums before reporting the sensor as
healthy. It must never probe or open the vehicle's CH340 port as a LiDAR. If
the LiDAR is absent, the page shows it disconnected while driving remains
available. If the HTTP viewer itself cannot start, make terminal reports that
error before starting the controller. Stopping the vehicle remains independent
of the viewer process.

## Validation

- Parser tests cover valid/invalid checksums, partial packets, noise before a
  header, angle wrap, and stale-scan detection using captured-format fixtures.
- Path tests cover forward, reverse, rotation, STOP, stale telemetry, and
  bounded elapsed time using the firmware's post-gain wheel targets.
- An integration test uses pseudo-terminals for both serial devices to confirm
  that `make terminal` starts the viewer, serves changing scan/path data, and
  exits cleanly with Q while sending STOP to the vehicle.
- A read-only hardware check confirms the LiDAR stream on `/dev/ttyUSB0` and
  the web page's live/stale status. Any movement test requires a clear area and
  the user's supervision; it is not a prerequisite for verifying the viewer.

## Explicit limits

The view does not produce an occupancy grid, loop closure, or corrected SLAM
pose. Wheel targets are desired speeds, and their signs and scale have not
been validated against physical travel in the current firmware. Scan points
are shown in the robot's local frame; they are not accumulated into a global
map. The exact LiDAR model remains unconfirmed because the available image
does not show its label and model-info queries did not return a response while
the scanner was streaming.
