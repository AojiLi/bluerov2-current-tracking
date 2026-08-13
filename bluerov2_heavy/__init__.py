"""BlueROV2 Heavy dynamics environments for Isaac Lab."""

import gymnasium as gym

from . import agents
from .bluerov2_heavy_env import (
    BlueROV2HeavyEnv,
    BlueROV2HeavyEnvCfg,
    BlueROV2HeavyStrongCurrentCfg,
    BlueROV2HeavyWrenchCfg,
)

gym.register(
    id="Isaac-BlueROV2Heavy-Direct-v1",
    entry_point=f"{__name__}.bluerov2_heavy_env:BlueROV2HeavyEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": BlueROV2HeavyEnvCfg},
)


gym.register(
    id="Isaac-BlueROV2Heavy-Wrench-Direct-v1",
    entry_point=f"{__name__}.bluerov2_heavy_env:BlueROV2HeavyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BlueROV2HeavyWrenchCfg,
        "rsl_rl_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchGRUPPORunnerCfg
        ),
        "rsl_rl_mlp_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchMLPPORunnerCfg
        ),
        "rsl_rl_gru_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchGRUPPORunnerCfg
        ),
    },
)


gym.register(
    id="Isaac-BlueROV2Heavy-StrongCurrent-Direct-v0",
    entry_point=f"{__name__}.bluerov2_heavy_env:BlueROV2HeavyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BlueROV2HeavyStrongCurrentCfg,
        "rsl_rl_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchMLPPORunnerCfg
        ),
        "rsl_rl_mlp_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchMLPPORunnerCfg
        ),
        "rsl_rl_gru_cfg_entry_point": (
            agents.rsl_rl_ppo_cfg.BlueROV2HeavyWrenchGRUPPORunnerCfg
        ),
    },
)

__all__ = [
    "BlueROV2HeavyEnv",
    "BlueROV2HeavyEnvCfg",
    "BlueROV2HeavyStrongCurrentCfg",
    "BlueROV2HeavyWrenchCfg",
]
