"""Additional registrations; imported explicitly after Isaac AppLauncher."""

import gymnasium as gym

from . import tasks  # noqa: F401

for task_id, config in {
    "WBC-Slow-Flat-IGRISC-CustomHand-v1": "WBCSlowFlatEnvCfg",
    "WBC-Slow-Flat-IGRISC-CustomHand-Nominal-v1": "WBCSlowFlatEnvCfg_NOMINAL",
    "WBC-Knee-Flat-IGRISC-CustomHand-v2": "WBCKneeFlatEnvCfg",
    "WBC-Knee-Flat-IGRISC-CustomHand-Nominal-v2": "WBCKneeFlatEnvCfg_NOMINAL",
    "WBC-Stable-Flat-IGRISC-CustomHand-v3": "WBCStableFlatEnvCfg",
    "WBC-Stable-Flat-IGRISC-CustomHand-Nominal-v3": "WBCStableFlatEnvCfg_NOMINAL",
    "WBC-Omni-Flat-IGRISC-CustomHand-v4": "WBCOmniFlatEnvCfg",
    "WBC-Omni-Flat-IGRISC-CustomHand-Nominal-v4": "WBCOmniFlatEnvCfg_NOMINAL",
    "WBC-OmniSym-Flat-IGRISC-CustomHand-v4": "WBCOmniFlatEnvCfg",
    "WBC-OmniTrack-Flat-IGRISC-CustomHand-v4": "WBCOmniTrackFlatEnvCfg",
    "WBC-OmniDistinct-Flat-IGRISC-CustomHand-v5": "WBCOmniDistinctFlatEnvCfg",
    "WBC-OmniDistinct-Flat-IGRISC-CustomHand-Nominal-v5": "WBCOmniDistinctFlatEnvCfg_NOMINAL",
}.items():
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"wbc_base.slow_env_cfg:{config}",
                "rsl_rl_cfg_entry_point": "wbc_base.slow_env_cfg:" + (
                    "WBCOmniDistinctPPORunnerCfg" if "OmniDistinct" in task_id else
                    "WBCOmniTrackPPORunnerCfg" if "OmniTrack" in task_id else
                    "WBCOmniSymPPORunnerCfg" if "OmniSym" in task_id else
                    "WBCOmniPPORunnerCfg" if "Omni" in task_id else
                    "WBCStablePPORunnerCfg" if "Stable" in task_id else
                    "WBCKneePPORunnerCfg" if "Knee" in task_id else "WBCSlowPPORunnerCfg"),
            },
        )
