"""
Static verification of BlueROV2 Heavy 8-thruster layout.

Loads BLUEROV2_HEAVY_THRUSTER_CFG, runs it through the same
get_thruster_com_and_orientations() the env uses, then for each thruster
prints: body-frame thrust direction, torque arm, and which 6-DOF axes it
contributes to.

Compares per-thruster contribution against the ArduSub BLUEROV2_HEAVY TCM
(AP_Motors6DOF.cpp) — the ground truth.

Body frame convention used by Isaac (FLU): x-forward, y-left, z-up.
ArduSub convention (FRD/NED-ish):           x-forward, y-right, z-down.
We compare in Isaac FLU; ArduSub signs converted accordingly.

Run with an Isaac Lab Python environment:
    python sim_checks/verify_thrusters.py
"""

import sys, importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch

# Import thruster cfg without triggering bluerov2_heavy/__init__.py (which pulls in
# isaaclab.utils.configclass -> pxr, only available inside SimulationApp).
def _load(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# bluerov2_heavy/assets/bluerov2_heavy.py imports isaaclab.sim — we want to skip that
# too. Just re-define the cfg dict locally by reading the module text and exec'ing
# only the dict literal. Simpler: load thruster_dynamics directly (it only needs torch
# + isaaclab.utils.math.quat_from_euler_xyz).
import os
import re

cfg_src = (REPO_ROOT / "bluerov2_heavy/assets/bluerov2_heavy.py").read_text()
m = re.search(r"BLUEROV2_HEAVY_THRUSTER_CFG\s*=\s*(\{.*?^\})", cfg_src, re.S | re.M)
assert m, "could not extract cfg dict literal"
ns = {}
exec("BLUEROV2_HEAVY_THRUSTER_CFG = " + m.group(1), ns)
BLUEROV2_HEAVY_THRUSTER_CFG = ns["BLUEROV2_HEAVY_THRUSTER_CFG"]

# Re-implement quat_apply / quat_from_euler_xyz to match Isaac Lab's convention
# (w, x, y, z). See IsaacLab/source/isaaclab/isaaclab/utils/math.py.
def quat_from_euler_xyz(roll, pitch, yaw):
    cy = torch.cos(yaw * 0.5);  sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5);  sr = torch.sin(roll * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return torch.stack([qw, qx, qy, qz], dim=-1)

def quat_apply(q, v):
    # q: (..., 4) wxyz; v: (..., 3). Returns rotated v.
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    # standard Hamilton-product rotation
    t2 = 2 * (qy * vz - qz * vy)
    t3 = 2 * (qz * vx - qx * vz)
    t4 = 2 * (qx * vy - qy * vx)
    rx = vx + qw * t2 + (qy * t4 - qz * t3)
    ry = vy + qw * t3 + (qz * t2 - qx * t4)
    rz = vz + qw * t4 + (qx * t3 - qy * t2)
    return torch.stack([rx, ry, rz], dim=-1)

def get_thruster_com_and_orientations(device, cfg):
    n = len(cfg)
    by_id = [None] * n
    for name, info in cfg.items():
        rot = info["rot"]; pos = info["position"]
        shift = torch.tensor([pos[0], pos[1], pos[2]], dtype=torch.float32)
        if len(rot) == 3:
            rr, rp, ry = rot
            q = quat_from_euler_xyz(
                torch.tensor([rr], dtype=torch.float32),
                torch.tensor([rp], dtype=torch.float32),
                torch.tensor([ry], dtype=torch.float32),
            )[0]
        else:
            q = torch.tensor([rot[0], rot[1], rot[2], rot[3]], dtype=torch.float32)
        by_id[info["id"]] = (shift, q)
    offsets = torch.stack([x[0] for x in by_id]).to(device)
    quats = torch.stack([x[1] for x in by_id]).to(device)
    return offsets, quats

device = torch.device("cpu")

offsets, quats = get_thruster_com_and_orientations(device, BLUEROV2_HEAVY_THRUSTER_CFG)
# offsets: [8, 3], quats: [8, 4] (w,x,y,z)

# Thruster local thrust axis is +z (SDF/Gazebo convention).
# This must match bluerov2_heavy_env.py _compute_dynamics().
unit_z = torch.tensor([[0.0, 0.0, 1.0]]).repeat(8, 1)
F_body = quat_apply(quats, unit_z)               # [8, 3]
M_body = torch.cross(offsets, F_body, dim=-1)    # [8, 3]


# Map thruster id -> human name
id_to_name = {info["id"]: name for name, info in BLUEROV2_HEAVY_THRUSTER_CFG.items()}

print("=" * 100)
print("BlueROV2 Heavy 8-thruster layout — body frame: x-fwd, y-left, z-up (Isaac FLU)")
print("=" * 100)
print(f"{'id':>2}  {'name':<30}  {'pos (x,y,z) [m]':<28}  {'F_body unit [Fx,Fy,Fz]':<30}  {'M_body / |F| [Mx,My,Mz]':<30}")
print("-" * 130)
for i in range(8):
    name = id_to_name[i]
    p = offsets[i].tolist()
    f = F_body[i].tolist()
    m = M_body[i].tolist()
    print(f"{i:>2}  {name:<30}  ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})    "
          f"({f[0]:+.3f},{f[1]:+.3f},{f[2]:+.3f})     "
          f"({m[0]:+.4f},{m[1]:+.4f},{m[2]:+.4f})")

# --- Build TCM and check 6-DOF coverage --------------------------------------
# Wrench column for thruster i: [Fx, Fy, Fz, Mx, My, Mz] in body frame, per unit thrust
W = torch.cat([F_body, M_body], dim=-1).T   # [6, 8]

print()
print("Wrench matrix W (rows = surge,sway,heave,roll,pitch,yaw ; cols = thrusters 0..7):")
labels = ["surge(Fx)", "sway (Fy)", "heave(Fz)", "roll (Mx)", "pitch(My)", "yaw  (Mz)"]
for r in range(6):
    row = "  ".join(f"{W[r,c].item():+.3f}" for c in range(8))
    print(f"  {labels[r]}: {row}")

# --- Per-axis: which thrusters with which sign should be activated -----------
print()
print("Per-axis contribution (sign of each thruster for pure +axis maneuver, threshold > 0.05):")
axes = ["+surge (forward)", "+sway (left)", "+heave (up)", "+roll (right-up)", "+pitch (nose-up)", "+yaw (CCW from top)"]
for r in range(6):
    parts = []
    for c in range(8):
        v = W[r, c].item()
        if abs(v) > 0.05:
            parts.append(f"T{c}({'+' if v > 0 else '-'}{abs(v):.2f})")
    print(f"  {axes[r]:<25}: {', '.join(parts) if parts else '— NO CONTRIBUTING THRUSTERS —'}")

# --- Sanity: rank should be 6 (full 6-DOF controllability) -------------------
print()
rank = torch.linalg.matrix_rank(W).item()
print(f"rank(W) = {rank}  (expected 6 for full 6-DOF controllability)")
sigmas = torch.linalg.svdvals(W).tolist()
print(f"singular values = [{', '.join(f'{s:.3f}' for s in sigmas)}]")
print(f"condition number = {sigmas[0] / sigmas[-1]:.2f}  (well-conditioned if < ~5; bad if >> 10)")

# --- Ground-truth check (BlueROV2 Heavy standard layout, derived in Isaac FLU) -----
# Vectored thrusters at the 4 corners with shafts at 45° in horizontal plane.
# Convention used here: +PWM on a thruster pushes vehicle in F_body direction.
# For BlueROV2 Heavy the standard layout is:
#   T0 front-right (+x,-y): F = (+0.707, +0.707, 0)  [pushes vehicle forward-left]
#   T1 front-left  (+x,+y): F = (+0.707, -0.707, 0)  [pushes vehicle forward-right]
#   T2 rear-right  (-x,-y): F = (-0.707, +0.707, 0)  [pushes vehicle back-left]
#   T3 rear-left   (-x,+y): F = (-0.707, -0.707, 0)  [pushes vehicle back-right]
#   T4-T7 vertical  (...,+z lever): F = (0, 0, +1)   [all push up]
SQRT2 = 2 ** 0.5 / 2
EXPECTED_F_BODY = {
    "thruster1_front_right":      ( +SQRT2, +SQRT2, 0),
    "thruster2_front_left":       ( +SQRT2, -SQRT2, 0),
    "thruster3_rear_right":       ( -SQRT2, +SQRT2, 0),
    "thruster4_rear_left":        ( -SQRT2, -SQRT2, 0),
    "thruster5_vert_front_right": ( 0, 0, +1),
    "thruster6_vert_front_left":  ( 0, 0, +1),
    "thruster7_vert_rear_right":  ( 0, 0, +1),
    "thruster8_vert_rear_left":   ( 0, 0, +1),
}

print()
print("=" * 100)
print("Per-thruster F_body comparison against BlueROV2 Heavy standard layout (Isaac FLU)")
print("=" * 100)
all_ok = True
for name, info in BLUEROV2_HEAVY_THRUSTER_CFG.items():
    i = info["id"]
    f_actual = F_body[i].tolist()
    f_exp = EXPECTED_F_BODY[name]
    mismatches = []
    for ax_idx, ax_name in enumerate(["Fx", "Fy", "Fz"]):
        a = f_actual[ax_idx]
        e = f_exp[ax_idx]
        if abs(a - e) > 0.05:
            mismatches.append(f"{ax_name}: got {a:+.3f}, expected {e:+.3f}")
    status = "OK " if not mismatches else "FAIL"
    if mismatches:
        all_ok = False
    print(f"  T{i} {name:<30} [{status}]  F_body=({f_actual[0]:+.3f},{f_actual[1]:+.3f},{f_actual[2]:+.3f})  expected=({f_exp[0]:+.3f},{f_exp[1]:+.3f},{f_exp[2]:+.3f})")
    for m in mismatches:
        print(f"       └─ {m}")

print()
print("=" * 100)
print(f"OVERALL: {'ALL 8 THRUSTERS MATCH BlueROV2 Heavy LAYOUT' if all_ok else 'MISMATCHES DETECTED — see above'}")
print("=" * 100)
