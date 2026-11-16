# Straight driving and stable growing map implementation plan

Goal: correct wheel speed imbalance while driving straight; keep mapped obstacles in a fixed world frame; grow the displayed map as travel expands.

Constraints: forward/reverse 0.36 m/s, pivot 15 RPM and its smoothing unchanged, calibrated direction signs unchanged. User requested code and flashing only; no live motion tests. No automated tests added/run without request.

- [x] Add bounded per-wheel encoder PI correction to straight drive only; compensate learned gyro bias in heading integration/control and suppress stopped yaw drift.
- [x] Publish coherent measured wheel telemetry to mapping, preserve command targets separately, handle yaw wrap and stationary gyro drift.
- [x] Expand occupancy storage in fixed-resolution chunks without discarding/reprojecting old cells; update each free/hit cell at most once per scan, preserving hit priority and requiring repeated observation of obstacles.
- [x] Align scans to established map landmarks when sufficiently constrained; fall back to odometry when geometry does not constrain motion. Skip writes on stale vehicle feedback. Keep expensive map work outside terminal callback locks.
- [x] Render map/path with the same world extents and uniform scale; label a distance ruler. Use grow-only path bounds.
- [x] Refresh source hashes/docs, compile firmware and Python/JavaScript syntax, flash and report actual verification limits.

Manual impact: GialongControl_Step is called by the 20 ms drive task. Motor wrappers feed the same physical driver/telemetry. telemetry_event feeds ViewerState and ROS adapter. OccupancyGrid is shared with ROS; expansion is enabled explicitly by ViewerState, preserving default fixed grid behavior. Browser API remains read-only. GitNexus tooling/index unavailable.
