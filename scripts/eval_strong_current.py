#!/usr/bin/env python3
"""Evaluate a 6-D wrench policy under paired horizontal-current scenarios.

Example:
    python scripts/eval_strong_current.py \
        --checkpoint logs/rsl_rl/bluerov2_strong_current_current_integral_mlp/RUN/model_450.pt \
        --speeds 0,0.4,0.8,1.0,1.2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


TASK_ID = "Isaac-BlueROV2Heavy-StrongCurrent-Direct-v0"
TRACKER_VARIANTS = ("lts", "current", "current_integral", "current_integral_aw")
REPO_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_DURATIONS_S = {
    "sine": 20.0,
    "turn": 18.0,
    "turbulence": 20.0,
    "overload_release": 18.0,
}
SCENARIO_BASE_SPEEDS_M_S = {
    "sine": 0.8,
    "turn": 1.2,
    "turbulence": 0.8,
    "overload_release": 1.4,
}
SINE_SETTLING_S = 4.0
SINE_PERIOD_S = 8.0
SINE_AMPLITUDE_M_S = 0.4
TURN_TIME_S = 6.0
TURN_DELTA_DEG = 90.0
TURBULENCE_SETTLING_S = 4.0
TURBULENCE_TAU_S = 0.5
TURBULENCE_SIGMA_M_S = 0.15
TURBULENCE_CLIP_M_S = 0.4
OVERLOAD_SPEED_M_S = 1.4
RELEASE_SPEED_M_S = 0.6
RELEASE_TIME_S = 6.0
RECOVERY_POSITION_THRESHOLD_M = 0.1
RECOVERY_ATTITUDE_THRESHOLD_RAD = 0.1
RECOVERY_HOLD_S = 1.0


def _float_csv(value: str, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated numbers") from exc
    if not values or not all(math.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError(f"{name} must contain finite numbers")
    return values


parser = argparse.ArgumentParser(
    description="Evaluate a BlueROV2 6-D wrench checkpoint in horizontal currents."
)
parser.add_argument(
    "--controller",
    choices=("policy", "pi"),
    default="policy",
    help="Controller implementation to evaluate (default: policy).",
)
parser.add_argument(
    "--checkpoint", type=Path, default=None, help="RSL-RL model_*.pt policy file."
)
parser.add_argument(
    "--variant",
    choices=TRACKER_VARIANTS,
    default="current_integral",
    help="Observation variant used by the checkpoint (default: current_integral).",
)
parser.add_argument(
    "--agent",
    choices=("auto", "mlp", "gru"),
    default="auto",
    help="Checkpoint architecture; auto infers it from the path (default: auto).",
)
parser.add_argument(
    "--speeds",
    default="0,0.4,0.8,1.0,1.2",
    help="Comma-separated current speeds in m/s for --scenario fixed.",
)
parser.add_argument(
    "--directions-deg",
    default="0,45,90,135,180,225,270,315",
    help="Comma-separated world-frame current headings in degrees (+X=0, +Y=90).",
)
parser.add_argument(
    "--replicates",
    type=int,
    default=8,
    help="Paired dynamics samples per current condition (default: 8).",
)
parser.add_argument(
    "--scenario",
    choices=("fixed", "sine", "turn", "turbulence", "overload_release"),
    default="fixed",
    help="Current profile (default: fixed).",
)
parser.add_argument(
    "--scenario-seed",
    type=int,
    default=20260812,
    help="Independent seed for stochastic current profiles (default: 20260812).",
)
parser.add_argument(
    "--training-seed",
    type=int,
    default=None,
    help="Training seed recorded as JSON metadata; it does not affect evaluation.",
)
parser.add_argument(
    "--duration-s",
    type=float,
    default=12.0,
    help="Run time for --scenario fixed (default: 12 s).",
)
parser.add_argument(
    "--steady-s",
    type=float,
    default=3.0,
    help="Final window used for steady-state errors (default: 3 s).",
)
parser.add_argument(
    "--seed", type=int, default=42, help="Evaluation seed (default: 42)."
)
parser.add_argument(
    "--nominal-dynamics",
    action="store_true",
    help="Disable dynamics randomization; current conditions remain paired.",
)
parser.add_argument(
    "--cop-offset-m",
    type=float,
    default=0.0,
    help=(
        "Fixed magnitude of the evaluation-only current center-of-pressure "
        "offset in the body frame (default: 0 m)."
    ),
)
parser.add_argument(
    "--cop-seed",
    type=int,
    default=20260812,
    help="Independent seed for paired current CoP directions (default: 20260812).",
)
parser.add_argument(
    "--output", type=Path, default=None, help="Optional JSON output path."
)
parser.add_argument(
    "--pi-horizontal-integral-gain",
    type=float,
    default=0.0,
    help="PI horizontal integral gain (default: 0, matching the retained config).",
)
parser.add_argument(
    "--pi-horizontal-integral-action-limit",
    type=float,
    default=0.0,
    help="PI horizontal integral action limit (default: 0).",
)
parser.add_argument(
    "--pi-max-force-action",
    type=float,
    default=1.0,
    help="PI force-axis action limit (default: 1, matching learned policies).",
)
parser.add_argument(
    "--pi-anti-windup",
    action="store_true",
    help="Apply the same mixer-aware conditional integration to classical PI.",
)
parser.add_argument(
    "--thrust-scale",
    type=float,
    default=1.0,
    help="Multiply all realized thruster forces after allocation (default: 1).",
)
parser.add_argument(
    "--drag-scale",
    type=float,
    default=1.0,
    help="Multiply all sampled linear and angular drag coefficients (default: 1).",
)
parser.add_argument(
    "--battery-voltage-v",
    type=float,
    default=16.0,
    help="Ideal speed-proportional battery-voltage proxy (default: 16 V).",
)
parser.add_argument(
    "--record-time-series",
    action="store_true",
    help="Include aggregate per-step traces in dynamic-scenario JSON output.",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()

try:
    speeds = _float_csv(args.speeds, "--speeds")
    directions_deg = _float_csv(args.directions_deg, "--directions-deg")
except argparse.ArgumentTypeError as exc:
    parser.error(str(exc))
if any(speed < 0.0 for speed in speeds):
    parser.error("--speeds cannot contain negative values")
if args.replicates <= 0:
    parser.error("--replicates must be positive")
if args.duration_s <= 0.0:
    parser.error("--duration-s must be positive")
if not math.isfinite(args.cop_offset_m) or args.cop_offset_m < 0.0:
    parser.error("--cop-offset-m must be a finite non-negative value")
if args.scenario == "fixed" and (
    args.steady_s <= 0.0 or args.steady_s > args.duration_s
):
    parser.error("--steady-s must be positive and no greater than --duration-s")

if args.controller == "policy" and args.checkpoint is None:
    parser.error("--checkpoint is required for --controller policy")
if args.checkpoint is not None:
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
if args.controller == "policy" and args.agent == "auto":
    checkpoint_name = str(args.checkpoint).lower()
    if "gru" in checkpoint_name:
        args.agent = "gru"
    elif "mlp" in checkpoint_name:
        args.agent = "mlp"
    else:
        parser.error("cannot infer checkpoint architecture; pass --agent mlp or --agent gru")
if args.pi_horizontal_integral_gain < 0.0:
    parser.error("--pi-horizontal-integral-gain cannot be negative")
if args.pi_horizontal_integral_action_limit < 0.0:
    parser.error("--pi-horizontal-integral-action-limit cannot be negative")
if args.pi_max_force_action <= 0.0 or args.pi_max_force_action > 1.0:
    parser.error("--pi-max-force-action must be in (0, 1]")
if args.pi_anti_windup and args.controller != "pi":
    parser.error("--pi-anti-windup requires --controller pi")
if not math.isfinite(args.thrust_scale) or args.thrust_scale <= 0.0:
    parser.error("--thrust-scale must be finite and positive")
if not math.isfinite(args.drag_scale) or args.drag_scale <= 0.0:
    parser.error("--drag-scale must be finite and positive")
if not math.isfinite(args.battery_voltage_v) or args.battery_voltage_v <= 0.0:
    parser.error("--battery-voltage-v must be finite and positive")
if (args.pi_horizontal_integral_gain == 0.0) != (
    args.pi_horizontal_integral_action_limit == 0.0
):
    parser.error(
        "PI horizontal integral gain and action limit must both be zero or positive"
    )

# Environment order is condition-major, replicate-minor. Fixed zero current has
# no heading; dynamic scenarios use one condition per initial heading.
conditions: list[tuple[float, float | None]] = []
if args.scenario == "fixed":
    for speed in speeds:
        if speed == 0.0:
            conditions.append((speed, None))
        else:
            conditions.extend(
                (speed, direction % 360.0) for direction in directions_deg
            )
else:
    base_speed = SCENARIO_BASE_SPEEDS_M_S[args.scenario]
    conditions.extend((base_speed, direction % 360.0) for direction in directions_deg)

sys.path.insert(0, str(REPO_ROOT))
simulation_app = AppLauncher(args).app


def _pair_dynamics(base_env, num_conditions: int, replicates: int) -> None:
    """Copy each first-condition dynamics draw across all current conditions."""

    import torch

    if num_conditions <= 1:
        return
    source = torch.arange(replicates, device=base_env.device, dtype=torch.long)
    paired_tensors = (
        base_env.masses,
        base_env.volumes,
        base_env.com_to_cob_offsets,
        base_env.drag_lin_coeffs,
        base_env.drag_ang_coeffs,
        base_env._thruster_efficiencies,
    )
    source_tau = base_env.thruster_dynamics.tau[source].clone()
    for condition_idx in range(1, num_conditions):
        target = source + condition_idx * replicates
        for tensor in paired_tensors:
            tensor[target] = tensor[source]
        base_env.thruster_dynamics.set_tau(target, source_tau)


def _build_paired_cop_offsets(
    magnitude_m: float,
    seed: int,
    num_conditions: int,
    replicates: int,
    device,
):
    """Draw one body-frame CoP offset per replicate and pair it across conditions."""

    import torch

    offsets_by_replicate = torch.zeros((replicates, 3), dtype=torch.float32)
    if magnitude_m > 0.0:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        offsets_by_replicate = torch.randn(
            (replicates, 3), generator=generator, dtype=torch.float32
        )
        offsets_by_replicate *= magnitude_m / torch.linalg.vector_norm(
            offsets_by_replicate, dim=-1, keepdim=True
        ).clamp_min(1.0e-12)
    paired_offsets = offsets_by_replicate.repeat(num_conditions, 1).to(device=device)
    return offsets_by_replicate, paired_offsets


def _summarize(indices, accumulators, steps: int, steady_steps: int) -> dict[str, float]:
    def mean(name: str):
        return accumulators[name][indices].mean()

    return {
        "position_steady_mean_m": mean("position_steady_sum").div(steady_steps).item(),
        "attitude_steady_mean_rad": mean("attitude_steady_sum").div(steady_steps).item(),
        "position_rms_m": mean("position_sq_sum").div(steps).sqrt().item(),
        "attitude_rms_rad": mean("attitude_sq_sum").div(steps).sqrt().item(),
        "position_iae_m_s": mean("position_sum").mul(accumulators["dt"]).item(),
        "attitude_iae_rad_s": mean("attitude_sum").mul(accumulators["dt"]).item(),
        "action_rms": mean("action_sq_sum").div(steps).sqrt().item(),
        "action_saturation_rate": mean("action_saturation_sum").div(steps).item(),
        "motor_utilization_mean": mean("motor_utilization_sum").div(steps).item(),
        "motor_saturation_rate": mean("motor_saturation_sum").div(steps).item(),
        "integral_gate_block_rate": mean("integral_block_sum").div(steps).item(),
        "integral_gate_any_block_rate": mean("integral_any_block_sum").div(steps).item(),
        "integral_gate_steady_block_rate": mean("integral_block_steady_sum")
        .div(steady_steps)
        .item(),
        "integral_gate_steady_any_block_rate": mean(
            "integral_any_block_steady_sum"
        )
        .div(steady_steps)
        .item(),
    }


def _build_dynamic_current_schedule(
    scenario: str,
    headings_deg: tuple[float, ...],
    replicates: int,
    steps: int,
    dt: float,
    scenario_seed: int,
    device,
):
    """Build a deterministic control-step current schedule on the env device."""

    import torch

    headings = torch.deg2rad(torch.tensor(headings_deg, dtype=torch.float32))
    num_conditions = len(headings_deg)
    schedule = torch.zeros((steps, num_conditions, replicates, 3), dtype=torch.float32)
    times = torch.arange(steps, dtype=torch.float32) * dt

    if scenario == "sine":
        phase = 2.0 * torch.pi * (times - SINE_SETTLING_S) / SINE_PERIOD_S
        speeds_t = torch.where(
            times < SINE_SETTLING_S,
            torch.full_like(times, SCENARIO_BASE_SPEEDS_M_S[scenario]),
            SCENARIO_BASE_SPEEDS_M_S[scenario]
            + SINE_AMPLITUDE_M_S * torch.sin(phase),
        )
        unit_vectors = torch.stack((torch.cos(headings), torch.sin(headings)), dim=-1)
        schedule[..., :2] = (
            speeds_t[:, None, None, None] * unit_vectors[None, :, None, :]
        )
    elif scenario == "turn":
        turn = torch.where(
            times[:, None] < TURN_TIME_S,
            torch.zeros((steps, 1), dtype=torch.float32),
            torch.full((steps, 1), math.radians(TURN_DELTA_DEG)),
        )
        angles = headings[None, :] + turn
        unit_vectors = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        schedule[..., :2] = (
            SCENARIO_BASE_SPEEDS_M_S[scenario] * unit_vectors[:, :, None, :]
        )
    elif scenario == "overload_release":
        speeds_t = torch.where(
            times < RELEASE_TIME_S,
            torch.full_like(times, OVERLOAD_SPEED_M_S),
            torch.full_like(times, RELEASE_SPEED_M_S),
        )
        unit_vectors = torch.stack((torch.cos(headings), torch.sin(headings)), dim=-1)
        schedule[..., :2] = (
            speeds_t[:, None, None, None] * unit_vectors[None, :, None, :]
        )
    elif scenario == "turbulence":
        generator = torch.Generator(device="cpu").manual_seed(scenario_seed)
        rho = math.exp(-dt / TURBULENCE_TAU_S)
        noise_scale = TURBULENCE_SIGMA_M_S * math.sqrt(1.0 - rho * rho)
        start_step = round(TURBULENCE_SETTLING_S / dt)
        perturbations = torch.zeros((steps, replicates, 2), dtype=torch.float32)
        state = torch.zeros((replicates, 2), dtype=torch.float32)
        for step in range(start_step, steps):
            state = rho * state + noise_scale * torch.randn(
                (replicates, 2), generator=generator
            )
            state_norm = torch.linalg.vector_norm(state, dim=-1, keepdim=True)
            state = state * torch.clamp(
                TURBULENCE_CLIP_M_S / state_norm.clamp_min(1.0e-12), max=1.0
            )
            perturbations[step] = state

        parallel = SCENARIO_BASE_SPEEDS_M_S[scenario] + perturbations[..., 0]
        perpendicular = perturbations[..., 1]
        cos_heading = torch.cos(headings)[None, :, None]
        sin_heading = torch.sin(headings)[None, :, None]
        schedule[..., 0] = (
            parallel[:, None, :] * cos_heading
            - perpendicular[:, None, :] * sin_heading
        )
        schedule[..., 1] = (
            parallel[:, None, :] * sin_heading
            + perpendicular[:, None, :] * cos_heading
        )
    else:
        raise ValueError(f"dynamic current schedule does not support {scenario!r}")

    schedule = schedule.reshape(steps, num_conditions * replicates, 3)
    if not torch.isfinite(schedule).all() or torch.count_nonzero(schedule[..., 2]):
        raise RuntimeError("dynamic current schedule must be finite and horizontal")
    return schedule.to(device=device)


def _summarize_dynamic(indices, samples, dt: float) -> dict[str, float | None]:
    """Summarize one dynamic measurement window over selected environments."""

    import torch

    position = samples["position"][:, indices]
    attitude = samples["attitude"][:, indices]
    action_sq = samples["action_sq"][:, indices]
    action_saturation = samples["action_saturation"][:, indices]
    motor_utilization = samples["motor_utilization"][:, indices]
    motor_saturation = samples["motor_saturation"][:, indices]
    current_speed = samples["current_speed"][:, indices]
    integral_norm = samples["integral_norm"][:, indices]
    integral_block = samples["integral_block"][:, indices]
    integral_any_block = samples["integral_any_block"][:, indices]

    recovery_steps = max(1, round(RECOVERY_HOLD_S / dt))
    recovered = torch.zeros(position.shape[1], dtype=torch.bool, device=position.device)
    recovery_time_mean_s = None
    if position.shape[0] >= recovery_steps:
        within_threshold = (
            (position < RECOVERY_POSITION_THRESHOLD_M)
            & (attitude < RECOVERY_ATTITUDE_THRESHOLD_RAD)
        )
        sustained = within_threshold.unfold(0, recovery_steps, 1).all(dim=-1)
        recovered = sustained.any(dim=0)
        if recovered.any():
            first_sustained_start = sustained.float().argmax(dim=0)
            recovery_time_mean_s = (
                first_sustained_start[recovered].float().mean().mul(dt).item()
            )

    return {
        "position_mean_m": position.mean().item(),
        "position_rms_m": position.square().mean().sqrt().item(),
        "position_p95_m": torch.quantile(position.flatten(), 0.95).item(),
        "position_peak_m": position.max().item(),
        "position_iae_m_s": position.sum(dim=0).mean().mul(dt).item(),
        "attitude_mean_rad": attitude.mean().item(),
        "attitude_rms_rad": attitude.square().mean().sqrt().item(),
        "attitude_p95_rad": torch.quantile(attitude.flatten(), 0.95).item(),
        "attitude_peak_rad": attitude.max().item(),
        "attitude_iae_rad_s": attitude.sum(dim=0).mean().mul(dt).item(),
        "action_rms": action_sq.mean().sqrt().item(),
        "action_saturation_rate": action_saturation.mean().item(),
        "motor_utilization_mean": motor_utilization.mean().item(),
        "motor_saturation_rate": motor_saturation.mean().item(),
        "current_rms_m_s": current_speed.square().mean().sqrt().item(),
        "current_peak_m_s": current_speed.max().item(),
        "integral_norm_start": integral_norm[0].mean().item(),
        "integral_norm_mean": integral_norm.mean().item(),
        "integral_norm_peak": integral_norm.max().item(),
        "integral_gate_block_rate": integral_block.mean().item(),
        "integral_gate_any_block_rate": integral_any_block.mean().item(),
        "recovery_rate": recovered.float().mean().item(),
        "recovery_time_mean_s": recovery_time_mean_s,
    }


def main() -> None:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import bluerov2_heavy  # noqa: F401 -- registers TASK_ID with Gym.
    from bluerov2_heavy.agents.rsl_rl_ppo_cfg import (
        BlueROV2HeavyWrenchGRUPPORunnerCfg,
        BlueROV2HeavyWrenchMLPPORunnerCfg,
    )
    from bluerov2_heavy.bluerov2_heavy_env import make_strong_current_cfg
    from low_level_tracker import (
        IsaacLabActionAdapter,
        TrackingReference,
        VehicleState,
        WaypointPIConfig,
        WaypointPIController,
    )

    imported_package = Path(bluerov2_heavy.__file__).resolve().parent
    if imported_package != REPO_ROOT / "bluerov2_heavy":
        raise RuntimeError(f"expected worktree package, imported {imported_package}")

    num_conditions = len(conditions)
    num_envs = num_conditions * args.replicates
    run_duration_s = (
        args.duration_s
        if args.scenario == "fixed"
        else SCENARIO_DURATIONS_S[args.scenario]
    )
    runner_cfg_type = (
        BlueROV2HeavyWrenchGRUPPORunnerCfg
        if args.controller == "policy" and args.agent == "gru"
        else BlueROV2HeavyWrenchMLPPORunnerCfg
    )
    agent_cfg = runner_cfg_type()
    agent_cfg.device = args.device

    env_cfg = make_strong_current_cfg(args.variant)
    if not env_cfg.use_wrench_action or env_cfg.action_space != 6:
        raise RuntimeError(f"{TASK_ID} must expose the 6-D wrench action contract")
    env_cfg.scene.num_envs = num_envs
    env_cfg.scene.env_spacing = 4.0
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.eval_mode = True
    env_cfg.random_push_enabled = False
    env_cfg.use_boundaries = False
    env_cfg.cap_episode_length = False
    env_cfg.episode_length_s = run_duration_s + 1.0
    env_cfg.goal_spawn_radius = 0.0
    env_cfg.init_guidance_rate = 0.0
    env_cfg.init_vel_max = 0.0
    env_cfg.domain_randomization.use_custom_randomization = not args.nominal_dynamics

    env = None
    try:
        torch.manual_seed(args.seed)
        env = gym.make(TASK_ID, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        base_env = env.unwrapped

        policy = None
        policy_module = None
        if args.controller == "policy":
            runner = OnPolicyRunner(
                env,
                agent_cfg.to_dict(),
                log_dir=None,
                device=base_env.device,
            )
            runner.load(str(args.checkpoint))
            policy_module = runner.alg.policy
            policy = runner.get_inference_policy(device=base_env.device)

        # Runner construction consumes the global Torch RNG, and MLP/GRU consume
        # different amounts. Re-seed here so every controller gets the same DR bank.
        base_env.seed(args.seed)
        env.reset()
        if not args.nominal_dynamics:
            _pair_dynamics(base_env, num_conditions, args.replicates)

        # Evaluation-only model sensitivity. The battery proxy assumes rotor
        # speed scales linearly with voltage, hence thrust scales quadratically.
        base_env._thruster_efficiencies.mul_(args.thrust_scale)
        base_env.drag_lin_coeffs.mul_(args.drag_scale)
        base_env.drag_ang_coeffs.mul_(args.drag_scale)
        battery_thrust_scale = (args.battery_voltage_v / 16.0) ** 2
        base_env.thruster_conversion.rotorConstant *= battery_thrust_scale

        device = base_env.device
        env_ids = torch.arange(num_envs, device=device, dtype=torch.long)
        cop_offsets_by_replicate_b, cop_offsets_b = _build_paired_cop_offsets(
            args.cop_offset_m,
            args.cop_seed,
            num_conditions,
            args.replicates,
            device,
        )
        base_env.configure_current_cop_offsets(cop_offsets_b)
        identity = torch.zeros((num_envs, 4), device=device)
        identity[:, 0] = 1.0
        base_env._goal.copy_(identity)

        pose = torch.zeros((num_envs, 7), device=device)
        pose[:, :3] = base_env._default_env_origins
        pose[:, 3] = 1.0
        base_env._robot.write_root_pose_to_sim(pose, env_ids)
        base_env._robot.write_root_velocity_to_sim(
            torch.zeros((num_envs, 6), device=device), env_ids
        )
        base_env._disturbance_force_b.zero_()
        base_env._disturbance_torque_b.zero_()
        if base_env._z_v is not None:
            base_env._z_v.zero_()
            base_env._z_q.zero_()
            base_env._integral_last_update_step.fill_(-1)
        dt = float(base_env.sim.cfg.dt * base_env.cfg.decimation)
        steps = max(1, round(run_duration_s / dt))
        current_schedule = None
        fixed_currents = None
        if args.scenario == "fixed":
            fixed_currents = torch.zeros((num_envs, 3), device=device)
            for condition_idx, (speed, direction_deg) in enumerate(conditions):
                if direction_deg is None:
                    continue
                angle = math.radians(direction_deg)
                start = condition_idx * args.replicates
                stop = start + args.replicates
                fixed_currents[start:stop, 0] = speed * math.cos(angle)
                fixed_currents[start:stop, 1] = speed * math.sin(angle)
            base_env.configure_water_current(fixed_currents)
            steady_steps = max(1, round(args.steady_s / dt))
            steady_start = steps - steady_steps
            measurement_start = steady_start
        else:
            dynamic_headings = tuple(
                float(direction_deg)
                for _, direction_deg in conditions
                if direction_deg is not None
            )
            current_schedule = _build_dynamic_current_schedule(
                args.scenario,
                dynamic_headings,
                args.replicates,
                steps,
                dt,
                args.scenario_seed,
                device,
            )
            if args.scenario == "turn":
                measurement_start_s = TURN_TIME_S
            elif args.scenario == "sine":
                measurement_start_s = SINE_SETTLING_S
            elif args.scenario == "turbulence":
                measurement_start_s = TURBULENCE_SETTLING_S
            else:
                measurement_start_s = RELEASE_TIME_S
            measurement_start = round(measurement_start_s / dt)
            steady_steps = 0
            steady_start = steps

        if policy_module is not None:
            policy_module.reset()
        obs = env.get_observations()

        pi_controller = None
        pi_adapter = None
        pi_reference = None
        if args.controller == "pi":
            pi_adapter = IsaacLabActionAdapter(device=device)
            pi_controller = WaypointPIController(
                num_envs,
                dt,
                device=device,
                config=WaypointPIConfig(
                    horizontal_integral_gain=args.pi_horizontal_integral_gain,
                    horizontal_integral_action_limit=(
                        args.pi_horizontal_integral_action_limit
                    ),
                    max_force_action=args.pi_max_force_action,
                    saturation_aware_integral=args.pi_anti_windup,
                ),
                action_to_motor_mixer=(
                    base_env._M_ARDUSUB * pi_adapter.signs
                    if args.pi_anti_windup
                    else None
                ),
            )
            pi_reference = TrackingReference(
                position_w=base_env._default_env_origins,
                quaternion_wxyz=base_env._goal,
            )
            pi_controller.reset()
        zeros = lambda: torch.zeros(num_envs, device=device)
        accumulators = {
            "position_sum": zeros(),
            "position_sq_sum": zeros(),
            "attitude_sum": zeros(),
            "attitude_sq_sum": zeros(),
            "position_steady_sum": zeros(),
            "attitude_steady_sum": zeros(),
            "action_sq_sum": zeros(),
            "action_saturation_sum": zeros(),
            "motor_utilization_sum": zeros(),
            "motor_saturation_sum": zeros(),
            "integral_block_sum": zeros(),
            "integral_any_block_sum": zeros(),
            "integral_block_steady_sum": zeros(),
            "integral_any_block_steady_sum": zeros(),
            "dt": dt,
        }
        dynamic_sample_lists = {
            "position": [],
            "attitude": [],
            "action_sq": [],
            "action_saturation": [],
            "motor_utilization": [],
            "motor_saturation": [],
            "current_speed": [],
            "integral_norm": [],
            "integral_block": [],
            "integral_any_block": [],
        }

        for step in range(steps):
            if current_schedule is not None:
                base_env.configure_water_current(current_schedule[step])
            with torch.inference_mode():
                if policy is not None:
                    actions = policy(obs)
                else:
                    state = VehicleState(
                        position_w=base_env._robot.data.root_pos_w,
                        quaternion_wxyz=base_env._robot.data.root_quat_w,
                        linear_velocity_b=base_env._robot.data.root_lin_vel_b,
                        angular_velocity_b=base_env._robot.data.root_ang_vel_b,
                    )
                    actions = pi_adapter(pi_controller.step(state, pi_reference))
            obs, _, _, _ = env.step(actions)

            position_error = torch.linalg.vector_norm(
                base_env._robot.data.root_pos_w - base_env._default_env_origins,
                dim=-1,
            )
            quat_dot = torch.sum(
                base_env._goal * base_env._robot.data.root_quat_w, dim=-1
            ).abs().clamp(max=1.0)
            attitude_error = 2.0 * torch.acos(quat_dot)
            if not torch.isfinite(position_error).all() or not torch.isfinite(
                attitude_error
            ).all():
                raise RuntimeError(f"non-finite state encountered at evaluation step {step}")

            applied_actions = base_env._actions
            mixed_motors = applied_actions @ base_env._M_ARDUSUB.t()
            action_sq = applied_actions.square().mean(dim=-1)
            action_saturation = (
                applied_actions.abs() >= 1.0 - 1.0e-6
            ).float().mean(dim=-1)
            motor_utilization = mixed_motors.clamp(-1.0, 1.0).abs().mean(dim=-1)
            motor_saturation = (
                mixed_motors.abs() >= 1.0 - 1.0e-6
            ).float().mean(dim=-1)
            if pi_controller is not None:
                integral_gate = pi_controller.integral_gate
                pi_integral = torch.cat(
                    (
                        pi_controller.horizontal_velocity_error_integral_w,
                        pi_controller.vertical_error_integral[:, None],
                        pi_controller.attitude_error_integral,
                    ),
                    dim=-1,
                )
                integral_norm = torch.linalg.vector_norm(pi_integral, dim=-1)
            elif base_env._integral_gate is not None:
                integral_gate = base_env._integral_gate
                integral_norm = torch.linalg.vector_norm(
                    torch.cat((base_env._z_v, base_env._z_q), dim=-1), dim=-1
                )
            else:
                integral_gate = torch.ones(
                    (num_envs, 6), dtype=torch.bool, device=device
                )
                integral_norm = torch.zeros_like(position_error)
            integral_block = (~integral_gate).float().mean(dim=-1)
            integral_any_block = (~integral_gate).any(dim=-1).float()
            accumulators["position_sum"] += position_error
            accumulators["position_sq_sum"] += position_error.square()
            accumulators["attitude_sum"] += attitude_error
            accumulators["attitude_sq_sum"] += attitude_error.square()
            accumulators["action_sq_sum"] += action_sq
            accumulators["action_saturation_sum"] += action_saturation
            accumulators["motor_utilization_sum"] += motor_utilization
            accumulators["motor_saturation_sum"] += motor_saturation
            accumulators["integral_block_sum"] += integral_block
            accumulators["integral_any_block_sum"] += integral_any_block
            if step >= steady_start:
                accumulators["position_steady_sum"] += position_error
                accumulators["attitude_steady_sum"] += attitude_error
                accumulators["integral_block_steady_sum"] += integral_block
                accumulators["integral_any_block_steady_sum"] += integral_any_block
            if current_schedule is not None:
                dynamic_sample_lists["position"].append(position_error.clone())
                dynamic_sample_lists["attitude"].append(attitude_error.clone())
                dynamic_sample_lists["action_sq"].append(action_sq.clone())
                dynamic_sample_lists["action_saturation"].append(
                    action_saturation.clone()
                )
                dynamic_sample_lists["motor_utilization"].append(
                    motor_utilization.clone()
                )
                dynamic_sample_lists["motor_saturation"].append(
                    motor_saturation.clone()
                )
                dynamic_sample_lists["current_speed"].append(
                    torch.linalg.vector_norm(current_schedule[step], dim=-1)
                )
                dynamic_sample_lists["integral_norm"].append(integral_norm.clone())
                dynamic_sample_lists["integral_block"].append(
                    integral_block.clone()
                )
                dynamic_sample_lists["integral_any_block"].append(
                    integral_any_block.clone()
                )

        if args.scenario == "fixed":
            condition_results = []
            for condition_idx, (speed, direction_deg) in enumerate(conditions):
                start = condition_idx * args.replicates
                indices = torch.arange(
                    start, start + args.replicates, device=device
                )
                condition_results.append(
                    {
                        "speed_m_s": speed,
                        "direction_deg": direction_deg,
                        **_summarize(indices, accumulators, steps, steady_steps),
                    }
                )
            aggregate = _summarize(env_ids, accumulators, steps, steady_steps)
            fixed_current_speed = torch.linalg.vector_norm(fixed_currents, dim=-1)
            current_rms_m_s = fixed_current_speed.square().mean().sqrt().item()
            current_peak_m_s = fixed_current_speed.max().item()
            scenario_parameters = {
                "speeds_m_s": list(speeds),
                "directions_deg": [direction % 360.0 for direction in directions_deg],
            }
        else:
            full_dynamic_samples = {
                name: torch.stack(values, dim=0)
                for name, values in dynamic_sample_lists.items()
            }
            dynamic_samples = {
                name: values[measurement_start:]
                for name, values in full_dynamic_samples.items()
            }
            condition_results = []
            for condition_idx, (base_speed, direction_deg) in enumerate(conditions):
                start = condition_idx * args.replicates
                indices = torch.arange(
                    start, start + args.replicates, device=device
                )
                replicate_results = []
                for replicate in range(args.replicates):
                    replicate_index = torch.tensor(
                        [start + replicate], device=device, dtype=torch.long
                    )
                    replicate_results.append(
                        {
                            "replicate": replicate,
                            **_summarize_dynamic(
                                replicate_index, dynamic_samples, dt
                            ),
                        }
                    )
                condition_results.append(
                    {
                        "base_speed_m_s": base_speed,
                        "direction_deg": direction_deg,
                        **_summarize_dynamic(indices, dynamic_samples, dt),
                        "replicates": replicate_results,
                    }
                )
            aggregate = _summarize_dynamic(env_ids, dynamic_samples, dt)
            current_rms_m_s = aggregate["current_rms_m_s"]
            current_peak_m_s = aggregate["current_peak_m_s"]
            if args.scenario == "sine":
                scenario_parameters = {
                    "base_speed_m_s": SCENARIO_BASE_SPEEDS_M_S[args.scenario],
                    "amplitude_m_s": SINE_AMPLITUDE_M_S,
                    "period_s": SINE_PERIOD_S,
                    "settling_s": SINE_SETTLING_S,
                }
            elif args.scenario == "turn":
                scenario_parameters = {
                    "speed_m_s": SCENARIO_BASE_SPEEDS_M_S[args.scenario],
                    "turn_time_s": TURN_TIME_S,
                    "turn_delta_deg": TURN_DELTA_DEG,
                }
            elif args.scenario == "turbulence":
                scenario_parameters = {
                    "base_speed_m_s": SCENARIO_BASE_SPEEDS_M_S[args.scenario],
                    "settling_s": TURBULENCE_SETTLING_S,
                    "ou_tau_s": TURBULENCE_TAU_S,
                    "ou_sigma_m_s": TURBULENCE_SIGMA_M_S,
                    "perturbation_clip_m_s": TURBULENCE_CLIP_M_S,
                    "model": "spatially_uniform_colored-current proxy",
                }
            else:
                scenario_parameters = {
                    "overload_speed_m_s": OVERLOAD_SPEED_M_S,
                    "release_speed_m_s": RELEASE_SPEED_M_S,
                    "release_time_s": RELEASE_TIME_S,
                }

            time_series = None
            if args.record_time_series:
                time_series = {
                    "time_s": (
                        (torch.arange(steps, device=device) + 1) * dt
                    ).tolist(),
                    "current_speed_m_s": full_dynamic_samples["current_speed"]
                    .mean(dim=1)
                    .tolist(),
                    "position_error_m": full_dynamic_samples["position"]
                    .mean(dim=1)
                    .tolist(),
                    "attitude_error_rad": full_dynamic_samples["attitude"]
                    .mean(dim=1)
                    .tolist(),
                    "integral_norm": full_dynamic_samples["integral_norm"]
                    .mean(dim=1)
                    .tolist(),
                    "integral_gate_block_rate": full_dynamic_samples[
                        "integral_block"
                    ]
                    .mean(dim=1)
                    .tolist(),
                    "integral_gate_any_block_rate": full_dynamic_samples[
                        "integral_any_block"
                    ]
                    .mean(dim=1)
                    .tolist(),
                    "motor_saturation_rate": full_dynamic_samples[
                        "motor_saturation"
                    ]
                    .mean(dim=1)
                    .tolist(),
                }

        summary = {
            "task": TASK_ID,
            "controller": args.controller,
            "checkpoint": (
                str(args.checkpoint) if args.checkpoint is not None else None
            ),
            "agent": args.agent if args.controller == "policy" else None,
            "variant": args.variant,
            "seed": args.seed,
            "evaluation_seed": args.seed,
            "training_seed": args.training_seed,
            "scenario": args.scenario,
            "scenario_seed": args.scenario_seed,
            "scenario_parameters": scenario_parameters,
            "paired_replicates": args.replicates,
            "randomized_dynamics": not args.nominal_dynamics,
            "current_cop_offset": {
                "magnitude_m": args.cop_offset_m,
                "seed": args.cop_seed,
                "frame": "body",
                "paired_across_conditions": True,
                "replicate_offsets_b_m": cop_offsets_by_replicate_b.tolist(),
            },
            "duration_s": steps * dt,
            "control_dt_s": dt,
            "current_rms_m_s": current_rms_m_s,
            "current_peak_m_s": current_peak_m_s,
            "pi_horizontal_integral_gain": (
                args.pi_horizontal_integral_gain if args.controller == "pi" else None
            ),
            "pi_horizontal_integral_action_limit": (
                args.pi_horizontal_integral_action_limit
                if args.controller == "pi"
                else None
            ),
            "pi_max_force_action": (
                args.pi_max_force_action if args.controller == "pi" else None
            ),
            "pi_anti_windup": (
                args.pi_anti_windup if args.controller == "pi" else None
            ),
            "model_sensitivity": {
                "thrust_scale": args.thrust_scale,
                "drag_scale": args.drag_scale,
                "battery_voltage_v": args.battery_voltage_v,
                "nominal_battery_voltage_v": 16.0,
                "battery_thrust_scale_proxy": battery_thrust_scale,
                "battery_model": "ideal rotor speed proportional to voltage",
            },
            "motor_utilization_definition": (
                "mean(abs(clip(raw normalized mixer command, -1, 1))); "
                "dimensionless normalized motor-command utilization, not physical thrust"
            ),
            "integral_norm_definition": (
                "L2 norm of the 6-D integral observation [z_v, z_q]; zero when "
                "the observation variant has no integral state"
            ),
            "aggregate": aggregate,
            "conditions": condition_results,
        }
        if args.scenario == "fixed":
            summary["steady_window_s"] = steady_steps * dt
        else:
            measurement_kind = "dynamic"
            if args.scenario == "turn":
                measurement_kind = "post-switch"
            elif args.scenario == "overload_release":
                measurement_kind = "post-release"
            summary["measurement_window_s"] = {
                "start": measurement_start * dt,
                "end": steps * dt,
                "kind": measurement_kind,
            }
            summary["recovery_criterion"] = {
                "position_below_m": RECOVERY_POSITION_THRESHOLD_M,
                "attitude_below_rad": RECOVERY_ATTITUDE_THRESHOLD_RAD,
                "continuous_duration_s": RECOVERY_HOLD_S,
                "time_reference": "measurement-window start",
            }
            if time_series is not None:
                summary["time_series"] = time_series
        json_text = json.dumps(summary, indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json_text + "\n", encoding="utf-8")
        print(json_text)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
