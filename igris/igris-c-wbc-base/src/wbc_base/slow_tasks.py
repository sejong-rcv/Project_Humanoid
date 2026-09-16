"""Additional registrations; imported explicitly after Isaac AppLauncher."""

import gymnasium as gym

from . import tasks  # noqa: F401

for task_id, config in {
    "WBC-Slow-Flat-IGRISC-CustomHand-v1": "WBCSlowFlatEnvCfg",
    "WBC-Slow-Flat-IGRISC-CustomHand-Nominal-v1": "WBCSlowFlatEnvCfg_NOMINAL",
    "WBC-Knee-Flat-IGRISC-CustomHand-v2": "WBCKneeFlatEnvCfg",
    "WBC-Knee-Flat-IGRISC-CustomHand-Nominal-v2": "WBCKneeFlatEnvCfg_NOMINAL",
}.items():
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"wbc_base.slow_env_cfg:{config}",
                "rsl_rl_cfg_entry_point": "wbc_base.slow_env_cfg:" + (
                    "WBCKneePPORunnerCfg" if "Knee" in task_id else "WBCSlowPPORunnerCfg"),
            },
        )
