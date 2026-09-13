# Shoulder Roll L PD identification protocol

## Question

With the manufacturer gravity compensation unchanged, find a Shoulder Roll L
gain pair that gives repeatable transient damping and quantify how much static
error remains at the extended-arm pose, first with the bare hand and then with
a fixed payload.

The current baseline is Kp=400, Kd=5 at about 0.2 rad. A +2 degree / 3 second
round trip completed without oscillation. The outbound one-second hold error
was 0.005151 rad and the return error was 0.000381 rad. This slow trial proves
the command path but is too slow to identify Kd.

## Fixed conditions

- Use manufacturer V4 Motion Mode through `igris-core`.
- Command only `l_shoulder_roll`; preserve every other final motor-space target.
- Send dq=0 and tau_ff=0. Do not alter manufacturer gravity compensation.
- Use Kp=400 throughout the Kd comparison.
- Start each run from HOME, enter LOW, wait at least 2 seconds, acquire the only
  LowCmd writer, and finish with one Hold followed by fresh STOP confirmation.
- Record q_cmd, motor q, motor dq, controller command gains, timestamp, and mode
  at 100 Hz. Record the arm pose and payload before each run.
- Stop the condition after one fault; do not retry automatically.

## Stage 1: dynamic Kd screen without payload

Use a +3 degree quintic excursion in 0.8 seconds, hold 1.5 seconds, return in
0.8 seconds, and hold 1.5 seconds. This has about 0.123 rad/s peak commanded
speed, enough to make the Kd term observable while remaining a small motion.

Run Kd in the conservative order 5.0, 3.5, then 2.0. Perform one run at each
value first. If all three remain inside the guards, repeat each condition twice
more, rotating the order so temperature and run order are not confounded.

For each run calculate:

- maximum absolute tracking error during outbound and return motion;
- signed overshoot after each endpoint;
- settling time to `abs(error) <= 0.01 rad` and `abs(dq) <= 0.02 rad/s` for
  0.5 continuous seconds;
- RMS tracking error during motion;
- mean and standard deviation of the final 1 second at each hold;
- peak measured speed;
- command-side PD effort estimate `Kp*error - Kd*dq`.

Select the lowest Kd that has no sustained oscillation, endpoint overshoot below
0.005 rad, and settling within 0.8 seconds. Call the result repeatable only if
three runs have hold-error spread at most 0.002 rad, peak-error spread at most
20 percent, and settling-time spread at most 0.15 seconds.

## Stage 2: extended-arm static hold without payload

Using the selected Kd and Kp=400, move Shoulder Roll L slowly to 1.526 rad and
hold in LOW for 5 seconds. Approach the target once from below and once from
above to expose direction-dependent friction or motor-side hysteresis. Repeat
each direction three times only after the first pair is safe.

The main result is the mean error over the final 2 seconds. Report its
command-side holding effort as `Kp*mean_error`; Kd must not be credited for
steady-state holding. Stop if absolute tracking error exceeds 0.05 rad, measured
speed exceeds 0.30 rad/s, any fixed motor moves more than 0.03 rad from its
captured start, telemetry becomes stale, the sender gap exceeds 50 ms, or a
second LowCmd writer appears.

## Stage 3: fixed-payload characterization

Attach the payload before HOME so the controller never has to predict the load
arrival time. Repeat the Stage 2 hold with 1 kg and then 2 kg. Use one run at
each mass first; repeat only conditions that stay inside the guards.

For each payload calculate the added equilibrium effort relative to the bare
hand:

`delta_tau_load = Kp * (mean_error_payload - mean_error_bare)`

If Kp=400 reaches the 0.05 rad error guard, the implied PD effort is about
20 Nm. Do not continue by raising Kp automatically. At that point the evidence
supports adding model/feedforward load compensation or revisiting the allowable
tracking error and torque margin.

## Decision sequence

1. Validate the faster 3 degree trajectory once at Kd=5.
2. Complete the Kd screen and select damping from transient metrics.
3. Measure bare-hand error at 1.526 rad.
4. Add fixed 1 kg, then fixed 2 kg, without changing gains.
5. Decide whether Kp=400/Kd-selected is sufficient or whether static load
   compensation is required.

