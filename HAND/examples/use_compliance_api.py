from compliance_control import ComplianceLimits, ComplianceTuning, run_compliance


sample_index = 0


def handle_torque(sample):
    """Called at 50 Hz; keep this function short and non-blocking."""

    global sample_index
    sample_index += 1
    # Print at 10 Hz while retaining every 50 Hz sample in the CSV log.
    if sample_index % 5 == 0:
        print(
            f"torque={sample.external_mcp_torque_Nm:+.3f} Nm "
            f"contact={sample.contact} state={sample.controller_state}"
        )

pwm_goal_percent = 15
pwm_safety_percent = 17

result = run_compliance(
    "config/gripper_id001_runtime.json",
    duration_s=60,
    limits=ComplianceLimits(
        external_torque_Nm=0.50,
        # 160 mA was observed; 180 mA leaves a small measurement margin.
        current_A=0.18,
        pwm_raw=round(pwm_safety_percent / 0.113),
        temperature_C=40.0,
    ),
    tuning=ComplianceTuning(
        # Increase this value to make displacement under load smaller.
        active_stiffness_Nm_per_rad=6.0,
        # Increase this value to maintain more closing torque after contact.
        closing_torque_bias_Nm=0.03,
        damping_ratio=1.0,
        virtual_inertia=0.02,
        # Actual XC330 position-controller output authority.
        goal_pwm_raw=round(pwm_goal_percent / 0.113),
    ),
    output="hardware_logs/api_compliance.csv",
    overwrite=True,
    on_torque=handle_torque,
)

print(result)
