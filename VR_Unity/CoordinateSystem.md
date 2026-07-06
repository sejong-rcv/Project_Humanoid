# Coordinate System Notes

This document records the coordinate-frame conventions used by the ArUco calibration scenes.

## Frames

`OpenCV image pixel`

- 2D image coordinates from marker detection and `cv::projectPoints`.
- `+x`: image right.
- `+y`: image down.
- Marker corners and projected axis points are stored in this frame.

`OpenCV camera`

- 3D camera frame used by `cv::solvePnP`.
- `T_Camera_DetectedMarker` is returned as `rvec/tvec`.
- The current Unity scenes use the pose directly as `position=(x,y,z)` and raw `rvec` rotation.

`DetectedMarker`

- Marker frame returned by the current OpenCV detection path.
- We keep this frame as detected instead of flipping only the marker `z` axis.
- Current observation: marker `+z` is opposite the physical paper normal.

`VR / Unity world`

- Unity world frame used by Quest passthrough placement.
- `+x`: right.
- `+y`: up from the floor.
- `+z`: forward.

`RobotBase`

- Robot root/base frame from the URDF.
- Robot placement uses this as the transform root.

`RightTCP`

- Right TCP frame computed from URDF + qpos.
- The robot marker is attached at the right TCP position.

## OpenCV Marker Pose To VR Marker Pose

For every detected marker:

```text
T_VR_DetectedMarker
= T_VR_Camera * T_Camera_DetectedMarker
```

The Unity-side interpretation of `T_Camera_DetectedMarker` is:

```text
position = (tvec.x, tvec.y, tvec.z)
rotation = raw rvec as an angle-axis rotation
```

The camera-image overlay also keeps OpenCV pixel coordinates unflipped:

```text
overlayFlipY = false
overlayY = (pixelY / imageHeight - 0.5) * overlayHeight
```

This matches the corrected test scene behavior where marker movement in the camera image and passthrough 3D marker movement agree.

## RightTCP To DetectedMarker

The right TCP and detected marker frames are related as:

```text
marker +X = tcp +X
marker +Y = tcp -Z
marker +Z = tcp +Y
```

With zero positional offset:

```text
T_RightTCP_DetectedMarker = RotX(-90 deg)
p_RightTCP_DetectedMarker = (0, 0, 0)
```

Therefore:

```text
T_RobotBase_DetectedMarker
= T_RobotBase_RightTCP * T_RightTCP_DetectedMarker
```

The FK input file is interpreted as `T_RobotBase_RightTCP`; the calibration scripts compose the `RightTCP_to_DetectedMarker` correction before using it as `T_RobotBase_DetectedMarker`.

## RobotMarkerCalibration

Inputs:

```text
T_VR_DetectedRobotMarker
T_VR_TableMarker
T_RobotBase_RightTCP
T_RightTCP_DetectedMarker
```

Derived:

```text
T_RobotBase_DetectedRobotMarker
= T_RobotBase_RightTCP * T_RightTCP_DetectedMarker

T_VR_RobotBase
= T_VR_DetectedRobotMarker * inverse(T_RobotBase_DetectedRobotMarker)

T_RobotBase_TableMarker
= T_RobotBase_DetectedRobotMarker
 * inverse(T_VR_DetectedRobotMarker)
 * T_VR_TableMarker
```

Each saved sample stores its own `T_RobotBase_TableMarker`. The session summary averages the sample poses and writes the latest session output.

## BaseCalibration

Input from the latest RobotMarkerCalibration session:

```text
T_RobotBase_TableMarker
```

Runtime detection:

```text
T_VR_TableMarker
= T_VR_Camera * T_Camera_TableMarker
```

Derived:

```text
T_VR_RobotBase
= T_VR_TableMarker * inverse(T_RobotBase_TableMarker)
```

`BaseCalibration` does not apply the TCP-to-marker correction directly because it consumes the already-corrected `T_RobotBase_TableMarker` from `RobotMarkerCalibration`.

## RobotPlacement

Inputs:

```text
Latest T_RobotBase_TableMarker
Live T_VR_TableMarker from current table marker detection
URDF-imported robot root
qpos
```

Derived placement:

```text
T_VR_RobotBase
= T_VR_TableMarker * inverse(T_RobotBase_TableMarker)
```

The URDF robot root is placed at `T_VR_RobotBase`. The placement scene should prefer live table-marker detection over a saved `T_VR_RobotBase` file because saved VR-world poses are tied to the tracking origin that existed when the calibration was recorded. If Quest tracking recenters after the headset is removed and worn again, live table-marker detection recomputes the robot pose in the new VR world frame.

The URDF robot is used as an AR visualizer in this stage. qpos is written to both the joint drive target and `ArticulationBody.jointPosition` so the imported robot is immediately posed before FK export or placement. After qpos is applied, `ArticulationBody` simulation is disabled so Unity physics does not keep moving joints while no IK/controller command is active.
