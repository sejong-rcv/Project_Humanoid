# 4090 ROS2 sensor reception

LeRobot recording, Record Web, Policy Web and the visualizer use `ros2/run.sh`.
The launcher selects the installed `install_igris6/five_sensor_msgs` overlay when
available. It contains both `CameraTactileBundle` and `CameraTactileBundle6`.
An explicit `FIVE_SENSOR_MSGS_PREFIX` takes precedence; machines without the
six-sensor overlay retain the original `install/five_sensor_msgs` default.

## IGRIS-C Wi-Fi address reached over Ethernet

On 2026-11-05 the robot's unchanged Fast DDS profile advertised `wlo1` at
`192.168.4.1`, although SSH used Ethernet `192.168.50.247`. The 4090 used
`enp3s0`, `192.168.50.12`. Its default route sent `192.168.4.1` toward an
unrelated phone hotspot, so ROS2 received no sensor samples.

The 4090 Ethernet connection now has this persistent host route:

```text
192.168.4.1/32 via 192.168.50.247 dev enp3s0
```

The route belongs to NetworkManager connection `Profile 1`, UUID
`d413c170-4361-420f-8b6f-fe97d67ecccd`. Inspect current addresses before reusing
these host-specific values. IGRIS-C files and services require no changes.

```bash
ip route get 192.168.4.1
nmcli -f ipv4.routes connection show d413c170-4361-420f-8b6f-fe97d67ecccd
# Install on this 4090 only if the route is missing:
nmcli connection modify d413c170-4361-420f-8b6f-fe97d67ecccd +ipv4.routes '192.168.4.1/32 192.168.50.247'
nmcli device modify enp3s0 +ipv4.routes '192.168.4.1/32 192.168.50.247'
```

The existing Fast DDS XML, ROS domain 0, BEST_EFFORT subscriptions and freshness
checks remain unchanged. No explicit discovery peer was needed. The route is
shared by every process, including already-running receivers.

To remove only this route from the saved profile and current connection:

```bash
nmcli connection modify d413c170-4361-420f-8b6f-fe97d67ecccd -ipv4.routes '192.168.4.1/32 192.168.50.247'
nmcli device modify enp3s0 -ipv4.routes '192.168.4.1/32 192.168.50.247'
```

Validation and rollback backups on the 4090 are in
`/home/rcv/Documents/Codex/ros2-receiver-fix-20261105/`.
Test overlay selection without ROS discovery using
`lerobot/.venv/bin/python ros2/test_launcher.py` (Python 3.12).

## 8-row tactile transmission

On 2026-11-05 the left board emits 8 firmware rows (530-byte AA55 frames), while
the right emits 12 (794 bytes). Both five- and six-sensor sender configurations
declare `rows: 8`, `cols: 32` for ROS output. Right-hand `firmware_rows: 12` makes
the parser validate and calibrate all 12 input rows before selecting the last 8,
matching the existing receiver crop. The left keeps all 8 native rows. The two USB adapters
advertise the same serial number, so physical by-path names distinguish
`tactile_0` (right, USB 3.3) and `tactile_1` (left, USB 3.1). Keep these physical
ports when reconnecting; ttyUSB numbering and the shared by-id link are unsuitable.

The shared `Ros2Tactile` receiver already accepts native 8×32 `32FC1` pressure
images. LeRobot, Record Web and inference configs request 8 rows and continue
to produce 80×320 heatmaps. Native 8-row samples are retained in full; older
12-row sources remain supported for 8-row consumers. Models explicitly requiring
12 rows still reject an 8-row source. No padding or row fabrication is performed.

The main checkout contains the shared launcher, receiver regression and sender
sources. `bash port_visualizer.sh` starts the main six-panel monitor using
`lerobot/examples/igris/visualizer_sensors.yaml`; recording and inference retain
their existing commands and configurations.

IGRIS-C capture runs from `/home/igrisc/workspace/tactile/run_sensors.sh`, and the
six-sensor synchronizer runs from `workspace/tactile/six_sensor/`. Both existing
systemd service names are unchanged. No task worktree is needed at runtime.
Prior files and unit overrides are backed up in
`/home/igrisc/.local/share/igris-tactile-main-backup-20261105/`. Network profiles are
unchanged. Restarting capture recalibrates both pads, which must be unloaded.
