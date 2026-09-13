# Shoulder Roll L V4 Kd path audit

Date: 2026-09-12

The deployed IG17 data path is:

`LowCmd.kd[16]` -> controller/bridge -> CAN control node -> V4 packet encoder -> motor.

Read-only evidence from `Igris-c`:

- `/robros/configs/hardware/IGRIS_C_1.yaml` identifies motor 17,
  `Shoulder_Roll_Left`, as `RMD_X6_P20_60` using protocol `v4`.
- Its configured `motion_mode_kd_scale` is `1.0` and
  `motion_mode_kd_max` is `-1.0`. This means this optional per-motor config
  does not impose the Kd=5 ceiling.
- `/robros/configs/controller/params.yaml` contains `kd_stiff_real[16] = 6.0`.
  The value can therefore remain 6 in the controller command state.
- The installed `/robros/ws/install/igris_c_can/lib/libigris_c_can.so`
  function `ProtocolV4::motionModeControlCommand` multiplies Kd by `819.0`,
  clips the encoded value to the 12-bit maximum `4095`, and converts it to an
  integer. The effective representable range is therefore `0..4095/819`, or
  `0..5.0`.

Consequences:

- Kd inputs 5 and 6 produce the same saturated CAN Kd field (`4095`).
- A successful SDK publish with Kd=6 only proves upstream acceptance. It does
  not prove that the motor applied Kd=6.
- The recorded Kd=6 trial in
  `runs/shoulder_roll_20260912_171325.json` must be interpreted as an effective
  V4 Kd=5 trial.
- For this motor path, Kd testing above 5 cannot add damping. Static hold error
  should be investigated through Kp, gravity/feedforward torque, saturation,
  and direction-dependent friction rather than a larger Kd.
