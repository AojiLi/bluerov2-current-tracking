#!/usr/bin/env python3
"""Evaluate low-level trackers on two fixed A* reference trajectories."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


TASK_ID = "Isaac-BlueROV2Heavy-StrongCurrent-Direct-v0"
REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("lts", "current", "current_integral", "current_integral_aw")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--route", choices=("turn", "zigzag"), required=True)
parser.add_argument("--controller", choices=("policy", "pi"), default="policy")
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--variant", choices=VARIANTS, default="current_integral_aw")
parser.add_argument("--agent", choices=("auto", "mlp", "gru"), default="auto")
parser.add_argument("--training-seed", type=int)
parser.add_argument("--seed", type=int, default=4042)
parser.add_argument("--replicates", type=int, default=8)
parser.add_argument("--reference-speed-m-s", type=float, default=0.35)
parser.add_argument("--current-speed-m-s", type=float, default=0.8)
parser.add_argument("--pi-anti-windup", action="store_true")
parser.add_argument(
    "--record-trace",
    action="store_true",
    help="store the closed-loop xy trace of every replicate in the summary",
)
parser.add_argument("--trace-stride", type=int, default=3)
parser.add_argument("--output", type=Path)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()

if args.controller == "policy" and args.checkpoint is None:
    parser.error("--checkpoint is required for policy evaluation")
if args.controller == "pi" and args.checkpoint is not None:
    parser.error("--checkpoint is not used by PI")
if args.pi_anti_windup and args.controller != "pi":
    parser.error("--pi-anti-windup requires --controller pi")
if args.replicates <= 0:
    parser.error("--replicates must be positive")
if args.reference_speed_m_s <= 0.0 or args.current_speed_m_s < 0.0:
    parser.error("speeds must be positive/non-negative")
if args.checkpoint is not None:
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
if args.controller == "policy" and args.agent == "auto":
    name = str(args.checkpoint).lower()
    if "gru" in name:
        args.agent = "gru"
    elif "mlp" in name:
        args.agent = "mlp"
    else:
        parser.error("cannot infer checkpoint architecture; pass --agent")

sys.path.insert(0, str(REPO_ROOT))
simulation_app = AppLauncher(args).app


def _build_route(route: str):
    from planning import AStarPlannerConfig, plan_astar_path

    cfg = AStarPlannerConfig(
        resolution=0.05,
        vehicle_radius=0.38,
        safety_margin=0.12,
        max_waypoint_spacing=0.35,
    )
    if route == "turn":
        centers = np.array([[2.1, 0.9, 0.0]], dtype=np.float32)
        half_extents = np.array([[0.25, 0.25, 1.0]], dtype=np.float32)
        bounds = (-0.5, 3.5, -0.5, 3.5)
        first = plan_astar_path(
            (0.0, 0.0), (3.0, 0.0), centers, half_extents,
            config=cfg, bounds=bounds,
        )
        second = plan_astar_path(
            (3.0, 0.0), (3.0, 3.0), centers, half_extents,
            config=cfg, bounds=bounds,
        )
        path_xy = np.concatenate((first, second[1:]), axis=0)
    else:
        centers = np.array(
            [[2.0, 0.8, 0.0], [4.0, -0.8, 0.0]], dtype=np.float32
        )
        half_extents = np.array(
            [[0.30, 1.30, 1.0], [0.30, 1.30, 1.0]], dtype=np.float32
        )
        path_xy = plan_astar_path(
            (0.0, 0.0),
            (6.0, 0.0),
            centers,
            half_extents,
            config=cfg,
            bounds=(-0.5, 6.5, -3.5, 3.5),
        )
    return path_xy, centers, half_extents, cfg


def _interpolate_path(path, cumulative_length, distance):
    import torch

    distance = min(float(distance), float(cumulative_length[-1]))
    segment = int(torch.searchsorted(cumulative_length, distance, right=True).item()) - 1
    segment = max(0, min(segment, path.shape[0] - 2))
    length = cumulative_length[segment + 1] - cumulative_length[segment]
    alpha = (distance - cumulative_length[segment]) / length.clamp_min(1.0e-12)
    return path[segment] + alpha * (path[segment + 1] - path[segment])


def _cross_track_distance(points_xy, path_xy):
    import torch

    starts = path_xy[:-1]
    segments = path_xy[1:] - starts
    relative = points_xy[:, None, :] - starts[None, :, :]
    alpha = (relative * segments).sum(dim=-1) / segments.square().sum(dim=-1)
    alpha = alpha.clamp(0.0, 1.0)
    nearest = starts[None, :, :] + alpha[..., None] * segments[None, :, :]
    return torch.linalg.vector_norm(points_xy[:, None, :] - nearest, dim=-1).min(dim=1).values


def _obstacle_clearance(points_xy, centers_xy, half_extents_xy, vehicle_radius):
    import torch

    q = (points_xy[:, None, :] - centers_xy[None, :, :]).abs() - half_extents_xy
    outside = torch.linalg.vector_norm(q.clamp_min(0.0), dim=-1)
    inside = q.max(dim=-1).values.clamp_max(0.0)
    signed_center_distance = outside + inside
    return signed_center_distance.min(dim=1).values - vehicle_radius


def main() -> None:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import bluerov2_heavy  # noqa: F401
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

    path_xy_np, centers_np, half_extents_np, planner_cfg = _build_route(args.route)
    path_length_m = float(np.linalg.norm(np.diff(path_xy_np, axis=0), axis=1).sum())
    run_duration_s = path_length_m / args.reference_speed_m_s + 8.0

    agent_cfg = (
        BlueROV2HeavyWrenchGRUPPORunnerCfg()
        if args.agent == "gru"
        else BlueROV2HeavyWrenchMLPPORunnerCfg()
    )
    agent_cfg.device = args.device
    effective_variant = args.variant if args.controller == "policy" else "current"
    env_cfg = make_strong_current_cfg(effective_variant)
    env_cfg.scene.num_envs = args.replicates
    env_cfg.scene.env_spacing = 10.0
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
    env_cfg.domain_randomization.use_custom_randomization = True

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
                env, agent_cfg.to_dict(), log_dir=None, device=base_env.device
            )
            runner.load(str(args.checkpoint))
            policy_module = runner.alg.policy
            policy = runner.get_inference_policy(device=base_env.device)

        base_env.seed(args.seed)
        env.reset()
        device = base_env.device
        num_envs = args.replicates
        env_ids = torch.arange(num_envs, device=device)
        fixed_origins = base_env._default_env_origins.clone()
        path_xy = torch.as_tensor(path_xy_np, device=device)
        path = torch.cat((path_xy, torch.zeros((path_xy.shape[0], 1), device=device)), dim=-1)
        segments = torch.linalg.vector_norm(path[1:] - path[:-1], dim=-1)
        cumulative_length = torch.cat((torch.zeros(1, device=device), segments.cumsum(0)))
        centers_xy = torch.as_tensor(centers_np[:, :2], device=device)
        half_extents_xy = torch.as_tensor(half_extents_np[:, :2], device=device)

        identity = torch.zeros((num_envs, 4), device=device)
        identity[:, 0] = 1.0
        base_env._goal.copy_(identity)
        pose = torch.zeros((num_envs, 7), device=device)
        pose[:, :3] = fixed_origins + path[0]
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
            base_env._integral_gate.fill_(True)
            base_env._integral_last_update_step.fill_(-1)
        current = torch.zeros((num_envs, 3), device=device)
        current[:, 1] = args.current_speed_m_s
        base_env.configure_water_current(current)

        dt = float(base_env.sim.cfg.dt * base_env.cfg.decimation)
        steps = math.ceil(run_duration_s / dt)
        adapter = IsaacLabActionAdapter(device=device)
        pi_controller = None
        if args.controller == "pi":
            pi_controller = WaypointPIController(
                num_envs,
                dt,
                device=device,
                config=WaypointPIConfig(
                    horizontal_integral_gain=0.5,
                    horizontal_integral_action_limit=0.75,
                    max_force_action=1.0,
                    saturation_aware_integral=args.pi_anti_windup,
                ),
                action_to_motor_mixer=(
                    base_env._M_ARDUSUB * adapter.signs
                    if args.pi_anti_windup
                    else None
                ),
            )
        if policy_module is not None:
            policy_module.reset()

        cross_track_samples = []
        motor_energy = torch.zeros(num_envs, device=device)
        motor_saturation = torch.zeros(num_envs, device=device)
        minimum_clearance = torch.full((num_envs,), torch.inf, device=device)
        collided = torch.zeros(num_envs, dtype=torch.bool, device=device)
        completed = torch.zeros_like(collided)
        completion_time = torch.full((num_envs,), torch.nan, device=device)
        gate_block_sum = torch.zeros(num_envs, device=device)
        trace_time = []
        trace_xy = []
        trace_reference_xy = []

        for step in range(steps):
            target_local = _interpolate_path(
                path, cumulative_length, (step + 1) * dt * args.reference_speed_m_s
            )
            target_w = fixed_origins + target_local
            base_env._default_env_origins.copy_(target_w)
            with torch.inference_mode():
                if policy is not None:
                    observations = env.get_observations()
                    actions = policy(observations)
                else:
                    state = VehicleState(
                        position_w=base_env._robot.data.root_pos_w,
                        quaternion_wxyz=base_env._robot.data.root_quat_w,
                        linear_velocity_b=base_env._robot.data.root_lin_vel_b,
                        angular_velocity_b=base_env._robot.data.root_ang_vel_b,
                    )
                    reference = TrackingReference(target_w, identity)
                    actions = adapter(pi_controller.step(state, reference))
            env.step(actions)

            positions_local = base_env._robot.data.root_pos_w - fixed_origins
            cross_track = _cross_track_distance(positions_local[:, :2], path_xy)
            cross_track_samples.append(cross_track)
            clearance = _obstacle_clearance(
                positions_local[:, :2],
                centers_xy,
                half_extents_xy,
                planner_cfg.vehicle_radius,
            )
            minimum_clearance = torch.minimum(minimum_clearance, clearance)
            collided |= clearance < 0.0
            goal_distance = torch.linalg.vector_norm(
                positions_local - path[-1], dim=-1
            )
            first_completion = (~completed) & (goal_distance < 0.25)
            completion_time[first_completion] = (step + 1) * dt
            completed |= first_completion

            mixed = base_env._actions @ base_env._M_ARDUSUB.t()
            clipped = mixed.clamp(-1.0, 1.0)
            motor_energy += clipped.square().mean(dim=-1) * dt
            motor_saturation += (mixed.abs() >= 1.0 - 1.0e-6).float().mean(dim=-1)
            if pi_controller is not None:
                gate = pi_controller.integral_gate
            elif base_env._integral_gate is not None:
                gate = base_env._integral_gate
            else:
                gate = torch.ones((num_envs, 6), dtype=torch.bool, device=device)
            gate_block_sum += (~gate).float().mean(dim=-1)

            if args.record_trace and step % args.trace_stride == 0:
                trace_time.append((step + 1) * dt)
                trace_xy.append(positions_local[:, :2].clone())
                trace_reference_xy.append(target_local[:2].clone())

        cross_track = torch.stack(cross_track_samples)
        success = completed & ~collided
        replicate_results = []
        for index in range(num_envs):
            replicate_results.append(
                {
                    "replicate": index,
                    "cross_track_rms_m": cross_track[:, index].square().mean().sqrt().item(),
                    "cross_track_p95_m": torch.quantile(cross_track[:, index], 0.95).item(),
                    "completed": bool(success[index].item()),
                    "completion_time_s": (
                        completion_time[index].item() if success[index] else None
                    ),
                    "minimum_obstacle_clearance_m": minimum_clearance[index].item(),
                    "normalized_motor_energy": motor_energy[index].item(),
                    "motor_saturation_rate": (motor_saturation[index] / steps).item(),
                    "integral_gate_block_rate": (gate_block_sum[index] / steps).item(),
                }
            )
        successful_times = completion_time[success]
        summary = {
            "task": TASK_ID,
            "route": args.route,
            "controller": args.controller,
            "variant": effective_variant,
            "agent": args.agent if args.controller == "policy" else None,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "training_seed": args.training_seed,
            "evaluation_seed": args.seed,
            "pi_anti_windup": args.pi_anti_windup if args.controller == "pi" else None,
            "paired_replicates": args.replicates,
            "path_xy_m": path_xy_np.tolist(),
            "path_length_m": path_length_m,
            "reference_speed_m_s": args.reference_speed_m_s,
            "reference_definition": "shared constant-speed arc-length trajectory",
            "current_velocity_w_m_s": [0.0, args.current_speed_m_s, 0.0],
            "obstacle_centers_local_m": centers_np.tolist(),
            "obstacle_half_extents_m": half_extents_np.tolist(),
            "clearance_definition": "2-D AABB surface distance minus 0.38 m vehicle radius",
            "obstacle_contact_model": "geometric failure criterion; no collision impulse",
            "normalized_motor_energy_definition": "integral mean(clipped motor command squared) dt",
            "aggregate": {
                "cross_track_rms_m": cross_track.square().mean().sqrt().item(),
                "cross_track_p95_m": torch.quantile(cross_track, 0.95).item(),
                "completion_rate": success.float().mean().item(),
                "completion_time_mean_s": (
                    successful_times.mean().item() if successful_times.numel() else None
                ),
                "minimum_obstacle_clearance_m": minimum_clearance.min().item(),
                "minimum_obstacle_clearance_mean_m": minimum_clearance.mean().item(),
                "normalized_motor_energy_mean": motor_energy.mean().item(),
                "motor_saturation_rate": motor_saturation.mean().div(steps).item(),
                "integral_gate_block_rate": gate_block_sum.mean().div(steps).item(),
            },
            "replicates": replicate_results,
        }
        if args.record_trace:
            summary["trace"] = {
                "stride": args.trace_stride,
                "time_s": trace_time,
                "reference_xy_m": torch.stack(trace_reference_xy).tolist(),
                "replicate_xy_m": torch.stack(trace_xy).transpose(0, 1).tolist(),
            }
        text = json.dumps(summary, indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
