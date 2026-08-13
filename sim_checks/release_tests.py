"""
Zero-action / fixed-action release tests for BlueROV2 Heavy.

Runs three scenarios in parallel (one per env):
  env 0  Test A — static-water release (zero action, zero velocity)
                  Heavy with neutral buoyancy (1.000) → almost no rise.
                  Slightly positive buoyancy (1.005) would give 0.05–0.15 m/s.
  env 1  Test B — surge step response (action = surge mix [+1,+1,-1,-1,0,0,0,0])
                  Should reach a steady forward velocity (real Heavy ≈ 1.5 m/s @ 16V).
  env 2  Test C — yaw decay (zero action, initial ω_z = 1 rad/s)
                  Quadratic drag should give ~1–2 s time constant.

Bypasses the RL reward/done machinery — we just step physics and log state.

Run with an Isaac Lab Python environment:
    python sim_checks/release_tests.py --headless
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Must launch SimulationApp before importing isaaclab
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
sim_app = app_launcher.app

# ---- Now safe to import isaaclab ----
import gymnasium as gym
import torch

import bluerov2_heavy  # registers Isaac-BlueROV2Heavy-Direct-v1
from bluerov2_heavy.bluerov2_heavy_env import BlueROV2HeavyEnvCfg

NUM_ENVS = 3
DURATION_S = 5.0
SIM_DT = 1 / 120.0
DECIMATION = 2
STEP_DT = SIM_DT * DECIMATION  # 1/60 s per env step
NUM_STEPS = int(DURATION_S / STEP_DT)


def make_env():
    cfg = BlueROV2HeavyEnvCfg()
    cfg.scene.num_envs = NUM_ENVS
    cfg.scene.env_spacing = 8.0
    cfg.eval_mode = True                   # no random init position
    cfg.episode_length_s = DURATION_S * 4   # never time out
    cfg.cap_episode_length = False
    cfg.use_boundaries = False              # don't terminate on bounds
    cfg.domain_randomization.use_custom_randomization = False
    cfg.starting_depth = 5.0
    cfg.goal_spawn_radius = 0.0
    cfg.init_guidance_rate = 0.0
    cfg.init_vel_max = 0.0
    return gym.make("Isaac-BlueROV2Heavy-Direct-v1", cfg=cfg)


def main():
    env = make_env()
    env.reset()
    device = env.unwrapped.device

    # Override env 2 to spin about z at 1 rad/s. write_root_velocity_to_sim takes
    # [num_envs, 6] = (lin_vel_w[3], ang_vel_w[3]).
    v = torch.zeros(NUM_ENVS, 6, device=device)
    v[2, 5] = 1.0
    env.unwrapped._robot.write_root_velocity_to_sim(v)

    # Per-env action map. Surge mix [+1,+1,-1,-1,0,0,0,0] uses thruster IDs 0..3
    # (the four vectored thrusters). After the +z thrust-axis fix this gives
    # pure surge in body frame (no sway/yaw bleed).
    surge_action = torch.tensor([+1, +1, -1, -1, 0, 0, 0, 0], device=device, dtype=torch.float32)

    def get_actions():
        a = torch.zeros(NUM_ENVS, 8, device=device)
        a[1] = surge_action
        return a

    log_pos = []   # world frame
    log_lin_w = []
    log_ang_w = []
    log_lin_b = []  # body frame

    for step in range(NUM_STEPS):
        actions = get_actions()
        env.step(actions)
        d = env.unwrapped._robot.data
        log_pos.append(d.root_pos_w.detach().clone().cpu())
        log_lin_w.append(d.root_lin_vel_w.detach().clone().cpu())
        log_ang_w.append(d.root_ang_vel_w.detach().clone().cpu())
        log_lin_b.append(d.root_lin_vel_b.detach().clone().cpu())

    pos = torch.stack(log_pos)        # [T, 3, 3]
    lin_w = torch.stack(log_lin_w)
    ang_w = torch.stack(log_ang_w)
    lin_b = torch.stack(log_lin_b)
    times = torch.arange(NUM_STEPS) * STEP_DT

    # Initial position at step 0 (after reset, before stepping)
    z0 = pos[0, :, 2]

    out = open("/tmp/release_results.txt", "w")
    def p(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        out.write(line + "\n")
        out.flush()

    p("")
    p("=" * 78)
    p(f"Static parameters (sanity):  mass={env.unwrapped.cfg.mass} kg, "
          f"volume={env.unwrapped.cfg.volume} m³, "
          f"buoyancy/weight={env.unwrapped.cfg.volume * env.unwrapped.cfg.water_rho / env.unwrapped.cfg.mass:.5f}")
    p(f"  CoB-CoM offset = {env.unwrapped.cfg.com_to_cob_offset.cpu().numpy()[0].tolist()}")
    p(f"  inertia (Ixx,Iyy,Izz) = {env.unwrapped.inertia_tensors[0].cpu().tolist()}")
    p("=" * 78)

    # --- Test A: static-water release -----------------------------------------
    p()
    p("=" * 78)
    p("TEST A — Static-water release (env 0, zero action, zero initial velocity)")
    p("=" * 78)
    z = pos[:, 0, 2]
    vz = lin_w[:, 0, 2]
    speed = torch.norm(lin_w[:, 0, :], dim=-1)
    p(f"  initial z = {z[0].item():+.4f} m   final z = {z[-1].item():+.4f} m   Δz = {(z[-1]-z[0]).item():+.4f} m")
    p(f"  vz: t=0.5s {vz[30].item():+.4f} m/s | t=1s {vz[60].item():+.4f} | t=2s {vz[120].item():+.4f} | t=5s {vz[-1].item():+.4f}")
    p(f"  total speed: t=0.5s {speed[30].item():.4f} m/s | t=1s {speed[60].item():.4f} | t=5s {speed[-1].item():.4f}")
    p(f"  Expected for Heavy with B/W=1.000: very slow drift (<0.02 m/s)")
    p(f"  Expected for Heavy with B/W=1.01:  0.05–0.15 m/s upward terminal")

    # --- Test B: surge step ---------------------------------------------------
    p()
    p("=" * 78)
    p("TEST B — Surge step response (env 1, action = [+1,+1,-1,-1,0,0,0,0])")
    p("=" * 78)
    vx_b = lin_b[:, 1, 0]
    vy_b = lin_b[:, 1, 1]
    vz_b = lin_b[:, 1, 2]
    p(f"  body-frame vx: t=0.5s {vx_b[30].item():+.3f} m/s | t=1s {vx_b[60].item():+.3f} | t=2s {vx_b[120].item():+.3f} | t=5s {vx_b[-1].item():+.3f}")
    p(f"  body-frame vy: t=0.5s {vy_b[30].item():+.4f} m/s | t=2s {vy_b[120].item():+.4f} | t=5s {vy_b[-1].item():+.4f}  (should ≈ 0 if surge mix is clean)")
    p(f"  body-frame vz: t=0.5s {vz_b[30].item():+.4f} m/s | t=2s {vz_b[120].item():+.4f} | t=5s {vz_b[-1].item():+.4f}  (should ≈ 0 + buoyancy drift)")
    p(f"  Expected real Heavy @ 16V: ~1.5 m/s steady forward")

    # --- Test C: yaw decay ----------------------------------------------------
    p()
    p("=" * 78)
    p("TEST C — Yaw angular-velocity decay (env 2, ω_z(0) = 1.0 rad/s, zero action)")
    p("=" * 78)
    wz = ang_w[:, 2, 2]
    wx = ang_w[:, 2, 0]
    wy = ang_w[:, 2, 1]
    p(f"  ω_z: t=0 {wz[0].item():+.4f} | t=0.5s {wz[30].item():+.4f} | t=1s {wz[60].item():+.4f} | t=2s {wz[120].item():+.4f} | t=5s {wz[-1].item():+.4f}  rad/s")
    p(f"  ω_x: t=0 {wx[0].item():+.4f} | t=5s {wx[-1].item():+.4f}  (should ≈ 0)")
    p(f"  ω_y: t=0 {wy[0].item():+.4f} | t=5s {wy[-1].item():+.4f}  (should ≈ 0)")
    # Find when ω_z drops to half
    half_idx = torch.where(torch.abs(wz) < 0.5)[0]
    if len(half_idx) > 0:
        t_half = times[half_idx[0]].item()
        p(f"  ω_z half-life ≈ {t_half:.2f} s  (quadratic drag prediction: ~1.7 s)")
    else:
        p(f"  ω_z never reaches 0.5 rad/s in {DURATION_S}s — drag too weak")

    p()
    p("=" * 78)
    p("Done.")
    p("=" * 78)

    env.close()
    sim_app.close()


if __name__ == "__main__":
    main()
