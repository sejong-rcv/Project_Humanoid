# RealTrajectorySend Head State and Distance Design

## Goal

Extend `RealTrajectorySendManager` so each ZMQ state contains the VR head pose sampled at the same timestamp as the controller poses, and the in-headset status adds one line reporting left EE, right EE, and head position distances to the current rendered robot pose.

## ZMQ State

When image sending is enabled, sample `OVRPlugin.Node.Head` with the camera timestamp used for `ControllerLeft` and `ControllerRight`. Cache the image, both controller-derived TCP poses, and head pose as one bundle. When image sending is disabled, read all three from the current transforms in the same update.

Convert the VR head pose into the configured EE reference frame using the same placement chain and Unity-to-URDF conversion used by the TCP poses. Do not cross the head pose. Add this top-level field to both image and pose-only JSON:

```json
"head": {"pos": [x, y, z], "quat": [x, y, z, w]}
```

`t_capture` remains the shared timestamp for the image, controller-derived TCP poses, and head pose.

## Distance Status

Find `left_tcp`, `right_tcp`, and `head_link2` under the instantiated `rcv_worker` hierarchy. Compute position-only Euclidean distances in Unity world space:

- `l_ee`: physical left controller-derived TCP to robot `left_tcp`
- `r_ee`: physical right controller-derived TCP to robot `right_tcp`
- `head`: VR HMD to robot `head_link2`

Append exactly one status line:

```text
distance l_ee/r_ee/head: 0.123/0.234/0.345 m
```

If any required pose or transform is unavailable, show `--` for that value without blocking ZMQ transmission.

## Scope

Change only `RealTrajectorySendManager.cs` plus narrowly scoped tests or validation tooling. Do not alter calibration files, robot profiles, URDF files, physical left/right processing, or the existing crossed ZMQ left/right TCP and button mapping.

## Verification

- A focused test or source-level regression check must fail before implementation because `head` state and the distance line are absent.
- After implementation, verify JSON contains `head` in both image and pose-only paths.
- Verify timestamped sampling requests `Head`, `ControllerLeft`, and `ControllerRight` with the same camera timestamp.
- Verify the distance labels map physical left/right to `left_tcp`/`right_tcp` and use `head_link2`.
- Compile the Unity project or the narrowest available C# project and inspect the final diff.
