# Six-sensor Record Web sender

Baseline: read-only snapshot of Igrisc `/home/igrisc/workspace/tactile` on 2026-11-03.
This directory imports the tested sender revision `1777016` into Project_Humanoid main.
The existing Igrisc capture service and deployed worktree are preserved.

`five-sensors.service` continues owning USB0/USB1, GoPro and tactile0/1 capture.
`run_six_sensor_sync.sh` subscribes to those five individual ROS topics on Igrisc and to
`igris_c_IG17/sensor/d435_color` using a read-only CycloneDDS reader. The native JPEG bytes
and original robot timestamp are retained. No camera restart, robot command, or tactile
recalibration is performed by this synchronizer.

All six original timestamps enter the existing ApproximateTimeSynchronizer. Its settings
remain 30 ms matching, USB1 +90 ms comparison offset, history 20, latest ready queue 1,
and 15 Hz output cap. Missing/stale inputs produce no complete bundle; nothing is filled.
The payload order is `[usb_camera_0, usb_camera_1, gopro, realsense]` and `[tactile_0, tactile_1]`.
`/sensors/bundle6` uses `five_sensor_msgs/msg/CameraTactileBundle6`, leaving the fixed-size
five-sensor type and `/sensors/bundle` compatible with existing policy/viewer processes.
Status is `/sensors/bundle6/status`. Independent receivers can add network traffic.

These are source read/decode timestamps, not hardware exposure synchronization.
RealSense optical latency is not calibrated; the USB1 correction is not copied to it.
The Igrisc bridge and existing captures share a host clock; the receiver checks calibrated
span <=40 ms, sequence, order, and strictly advancing timestamps for all six inputs.

`igris_c_msgs_generated.py` was copied unchanged from the verified generated wire types at
`/home/rcv/workspace/Project_Humanoid/igris/igris-lerobot/messages/igris_c_msgs_generated.py`.
Do not replace it with hand-written DDS type mirrors.

Build the message package with `bash build_sensor_msgs.sh` on Igrisc. The launcher expects
`.sensor-deps` to point to the existing PyAV dependencies and `.dds-deps` to an isolated
CycloneDDS 11.0.1 installation. It does not modify the active capture environment.
Run `bash run_six_sensor_sync.sh --duration 30 --report /tmp/six-sensor-check.json` for a
bounded sensor-only check, or install a separate user service for continuous reception.
Stop only that new service to roll back; the original five-sensor stack is unchanged.
