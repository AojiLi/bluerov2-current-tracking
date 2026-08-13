# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Thruster dynamics for BlueROV2 Heavy (8 thrusters).

Adapted from isaac-auv-env/thruster_dynamics.py (originally written for the
6-thruster WarpAUV by Ethan Fahnestock). Two changes:
  - get_thruster_com_and_orientations() now takes a cfg dict so it isn't
    hard-coded to 6 thrusters. Pattern borrowed from
    npragin/learning-based-docking.
  - Default thruster ordering is the BlueROV2 Heavy layout
    (4 vectored + 4 vertical), data taken from the SDF in
    clydemcqueen/bluerov2_gz (MIT).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import torch


def pwm_to_rotor_speed(commands: torch.Tensor, deadband: float) -> torch.Tensor:
    """Map normalized ESC commands to rotor speed without dynamic indexing."""

    if deadband < 0.0:
        raise ValueError("deadband must be non-negative")

    commands_squared = commands * commands
    forward = -139.0 * commands_squared + 500.0 * commands + 8.28
    reverse = 161.0 * commands_squared + 517.86 * commands - 5.72
    return torch.where(
        commands >= deadband,
        forward,
        # Multiplication preserves NaNs from invalid commands while producing
        # zero throughout the finite deadband, matching the previous mapping.
        torch.where(commands <= -deadband, reverse, commands * 0.0),
    )


def get_thruster_com_and_orientations(device, cfg):
    """Build thruster offset / quaternion tensors from a cfg dict.

    cfg is a mapping  name -> {"id": int, "position": (x,y,z),
                                "rot": (roll,pitch,yaw)  OR  (w,vx,vy,vz)}.
    The order in the returned tensors is by the cfg entries' "id" field.

    Returns:
      thruster_com_offsets: [N, 3]  vector COM -> thruster, body frame
      thruster_quats:        [N, 4] quaternion (w, x, y, z) body -> thruster frame
    """
    from isaaclab.utils.math import quat_from_euler_xyz

    n = len(cfg)
    by_id = [None] * n
    for name, info in cfg.items():
        rot = info["rot"]
        pos = info["position"]
        shift = torch.tensor([pos[0], pos[1], pos[2]], dtype=torch.float32)
        if len(rot) == 3:
            rr, rp, ry = rot
            q = quat_from_euler_xyz(
                torch.tensor([rr], dtype=torch.float32),
                torch.tensor([rp], dtype=torch.float32),
                torch.tensor([ry], dtype=torch.float32),
            )[0]
        elif len(rot) == 4:
            q = torch.tensor([rot[0], rot[1], rot[2], rot[3]], dtype=torch.float32)
        else:
            raise ValueError(f"thruster '{name}' rot must have 3 (rpy) or 4 (quat) elements")
        if by_id[info["id"]] is not None:
            raise ValueError(f"duplicate thruster id {info['id']} in cfg")
        by_id[info["id"]] = (shift, q)
    if any(x is None for x in by_id):
        raise ValueError("thruster cfg ids must be a contiguous 0..N-1 range")

    thruster_com_offsets = torch.stack([x[0] for x in by_id]).to(device).requires_grad_(False)
    thruster_quats = torch.stack([x[1] for x in by_id]).to(device).requires_grad_(False)
    return thruster_com_offsets, thruster_quats


class Dynamics(ABC):

    def __init__(self, numEnvs: int, num_thrusters_per_env: int, device: torch.device) -> None:
        self.numEnvs = numEnvs
        self.num_thrusters_per_env = num_thrusters_per_env
        self.device = device
        self.reset_all()

    def reset(self, maskArr):
        self.state[maskArr, :] = 0.0
        self.prevTime[maskArr] = -1.0

    def reset_all(self):
        self.state = torch.zeros(
            (self.numEnvs, self.num_thrusters_per_env),
            dtype=torch.float32, device=self.device, requires_grad=False,
        )
        self.prevTime = torch.ones(
            (self.numEnvs,), dtype=torch.float32, device=self.device, requires_grad=False
        ) * -1.0

    @abstractmethod
    def update(self, cmd: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pass


class DynamicsFirstOrder(Dynamics):

    def __init__(self, numEnvs: int, num_thrusters_per_env: int, tau, device: torch.device):
        super().__init__(numEnvs=numEnvs, num_thrusters_per_env=num_thrusters_per_env, device=device)
        # Promote scalar tau to a per-env tensor so DR can resample per env.
        if torch.is_tensor(tau):
            self.tau = tau.to(device).float()
        else:
            self.tau = torch.full((numEnvs,), float(tau), device=device, dtype=torch.float32)
        self._fixed_step_dt: float | None = None
        self._fixed_step_alpha: torch.Tensor | None = None
        self._fixed_step_one_minus_alpha: torch.Tensor | None = None

    def configure_fixed_step(self, dt: float) -> None:
        """Cache per-environment filter coefficients for a fixed physics step."""

        if dt <= 0.0:
            raise ValueError("dt must be positive")
        self._fixed_step_dt = float(dt)
        self._fixed_step_alpha = torch.exp(-self._fixed_step_dt / self.tau).unsqueeze(-1)
        self._fixed_step_one_minus_alpha = 1.0 - self._fixed_step_alpha

    def set_tau(self, env_ids, tau: torch.Tensor) -> None:
        """Update time constants and refresh cached coefficients for reset envs."""

        self.tau[env_ids] = tau
        if self._fixed_step_dt is not None:
            alpha = torch.exp(-self._fixed_step_dt / self.tau[env_ids]).unsqueeze(-1)
            self._fixed_step_alpha[env_ids] = alpha
            self._fixed_step_one_minus_alpha[env_ids] = 1.0 - alpha

    def update(self, cmd: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # Initialize prevTime on first call (per env after reset).
        self.prevTime[self.prevTime < 0] = t[self.prevTime < 0]
        # Clamp negative dt — happens transiently if env resets while sim time wraps.
        dt = torch.clamp(t - self.prevTime, min=0.0)
        # First-order filter: state(t) = state(t-dt)·α + cmd·(1-α),  α = exp(-dt/τ)
        # Was previously bypassed (alpha set to zero → instant response, matching the
        # WarpAUV paper's "zero-order" choice). Restored 2026-05-05 for sim2real fidelity:
        # T200 ESC ramp ~50 ms, dyn_time_constant=0.05 s.
        alpha = torch.exp(-dt / self.tau)
        self.state = self.state * alpha.unsqueeze(-1) + (1.0 - alpha).unsqueeze(-1) * cmd
        self.prevTime = t
        return self.state

    def step(self, cmd: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
        """Advance the actuator state by one known physics time step.

        This path avoids deriving actuator time from an episode counter, which
        is only incremented once per policy step and is therefore incorrect
        when the environment uses physics decimation.
        """

        if torch.is_tensor(dt):
            dt_tensor = dt.to(device=self.device, dtype=torch.float32)
            alpha = torch.exp(-dt_tensor / self.tau).unsqueeze(-1)
            one_minus_alpha = 1.0 - alpha
        else:
            if self._fixed_step_dt != float(dt):
                self.configure_fixed_step(float(dt))
            alpha = self._fixed_step_alpha
            one_minus_alpha = self._fixed_step_one_minus_alpha

        self.state.mul_(alpha)
        self.state.addcmul_(cmd, one_minus_alpha)
        return self.state


@dataclass
class ConversionFunction(ABC):
    @abstractmethod
    def convert(self, cmd: torch.Tensor) -> torch.Tensor:
        pass


class ConversionFunctionBasic(ConversionFunction):
    rotorConstant: float

    def __init__(self, rotorConstant: float):
        super().__init__()
        self.rotorConstant = rotorConstant

    def convert(self, cmd: torch.Tensor) -> torch.Tensor:
        return self.rotorConstant * torch.abs(cmd) * cmd
