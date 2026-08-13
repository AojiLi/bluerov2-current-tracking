#!/usr/bin/env python3
"""Train one BlueROV2 6-D-wrench strong-current tracker ablation."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


TASK_ID = "Isaac-BlueROV2Heavy-StrongCurrent-Direct-v0"
TRACKER_VARIANTS = ("lts", "current", "current_integral", "current_integral_aw")
REPO_ROOT = Path(__file__).resolve().parents[1]


parser = argparse.ArgumentParser(
    description=f"Train {TASK_ID} with an MLP or GRU policy."
)
parser.add_argument(
    "--agent",
    choices=("gru", "mlp"),
    default="mlp",
    help="Policy architecture (default: mlp).",
)
parser.add_argument(
    "--variant",
    choices=TRACKER_VARIANTS,
    default="current_integral",
    help="Fair strong-current ablation to train (default: current_integral).",
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=2048,
    help="Number of parallel Isaac Lab environments (default: 2048).",
)
parser.add_argument(
    "--max_iterations",
    type=int,
    default=None,
    help="Override the runner's training iterations.",
)
parser.add_argument("--seed", type=int, default=42, help="Training seed (default: 42).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.num_envs <= 0:
    parser.error("--num_envs must be positive")
if args.max_iterations is not None and args.max_iterations <= 0:
    parser.error("--max_iterations must be positive")

# Make the checkout authoritative even if another bluerov2_heavy is installed.
sys.path.insert(0, str(REPO_ROOT))

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    """Build the registered wrench task and run PPO training."""

    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import bluerov2_heavy  # noqa: F401 -- registers TASK_ID with Gym.
    from bluerov2_heavy.agents.rsl_rl_ppo_cfg import (
        BlueROV2HeavyWrenchGRUPPORunnerCfg,
        BlueROV2HeavyWrenchMLPPORunnerCfg,
    )
    from bluerov2_heavy.bluerov2_heavy_env import make_strong_current_cfg

    imported_package = Path(bluerov2_heavy.__file__).resolve().parent
    expected_package = REPO_ROOT / "bluerov2_heavy"
    if imported_package != expected_package:
        raise RuntimeError(
            f"expected worktree package {expected_package}, imported {imported_package}"
        )

    runner_cfg_type = (
        BlueROV2HeavyWrenchGRUPPORunnerCfg
        if args.agent == "gru"
        else BlueROV2HeavyWrenchMLPPORunnerCfg
    )
    agent_cfg = runner_cfg_type()
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent_cfg.experiment_name = (
        f"bluerov2_strong_current_{args.variant}_{args.agent}"
    )
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations

    env_cfg = make_strong_current_cfg(args.variant)
    if not env_cfg.use_wrench_action or env_cfg.action_space != 6:
        raise RuntimeError(f"{TASK_ID} must expose the 6-D wrench action contract")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{timestamp}_seed{args.seed}"
    log_dir = REPO_ROOT / "logs" / "rsl_rl" / agent_cfg.experiment_name / run_name
    env_cfg.log_dir = str(log_dir)
    print(
        f"[INFO] task={TASK_ID} variant={args.variant} "
        f"agent={args.agent} device={args.device}"
    )
    print(f"[INFO] num_envs={args.num_envs} log_dir={log_dir}")

    env = None
    try:
        env = gym.make(TASK_ID, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=str(log_dir),
            device=agent_cfg.device,
        )
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations,
            init_at_random_ep_len=False,
        )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
