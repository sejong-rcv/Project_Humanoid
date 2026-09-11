import gymnasium as gym

from . import agents  # noqa: F401

gym.register(
    id="Igris-Tracking-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
    },
)
gym.register(
    id="Igris-Tracking-Flat-Distill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
    },
)
gym.register(
    id="Igris-Tracking-Flat-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatEvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
    },
)

for _suffix, _cls in (("", "IgrisTrackingFlatDeployEnvCfg"), ("-Distill", "IgrisTrackingFlatDistillDeployEnvCfg"), ("-Eval", "IgrisTrackingFlatEvalDeployEnvCfg")):
    gym.register(
        id=f"Igris-Tracking-Flat{_suffix}-Deploy-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.flat_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
            "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
        },
    )

for _suffix, _cls in (("", "IgrisTrackingFlatDelayEnvCfg"), ("-Distill", "IgrisTrackingFlatDistillDelayEnvCfg"), ("-Eval", "IgrisTrackingFlatEvalDelayEnvCfg")):
    gym.register(
        id=f"Igris-Tracking-Flat{_suffix}-Delay-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.flat_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
            "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
        },
    )

for _suffix, _cls in (("", "IgrisTrackingFlatDCEnvCfg"), ("-Distill", "IgrisTrackingFlatDistillDCEnvCfg"), ("-Eval", "IgrisTrackingFlatEvalDCEnvCfg")):
    gym.register(
        id=f"Igris-Tracking-Flat{_suffix}-DC-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.flat_env_cfg:{_cls}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
            "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
        },
    )

gym.register(
    id="Igris-Tracking-Flat-Eval-DC-RCV-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:IgrisTrackingFlatEvalDCRcvEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:IgrisTrackingPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{__name__}.agents.rsl_rl_distillation_cfg:IgrisTrackingDistillationRunnerCfg",
    },
)
