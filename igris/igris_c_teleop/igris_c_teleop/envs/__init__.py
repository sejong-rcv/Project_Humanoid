import gymnasium as gym

gym.register(
    id="Igris-Teleop-UpperBody-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.teleop_env_cfg:IgrisCTeleopEnvCfg"},
)
