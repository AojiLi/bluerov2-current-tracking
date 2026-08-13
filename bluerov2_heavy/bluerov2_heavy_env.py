"""
BlueROV2 Heavy environment for IsaacLab.

Adapted from isaac-auv-env/warpauv_env.py (BSD-3-Clause). Key differences:
  - 8 thrusters (4 vectored + 4 vertical), parameterized via NUM_THRUSTERS
  - Heavy mass / inertia / volume from clydemcqueen/bluerov2_gz model.sdf
  - Uses BLUEROV2_HEAVY_THRUSTER_CFG dict to drive thruster geometry
"""

from __future__ import annotations

import random
import math
import torch
from collections.abc import Sequence

from low_level_tracker.anti_windup import anti_windup_gate
from .assets.bluerov2_heavy import BLUEROV2_HEAVY_CFG, BLUEROV2_HEAVY_THRUSTER_CFG

NUM_THRUSTERS = 8

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform, normalize
from isaaclab.markers import CUBOID_MARKER_CFG, VisualizationMarkers, RED_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG, BLUE_ARROW_X_MARKER_CFG
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_angle_axis, quat_mul
import isaaclab.utils.math as math_utils

##
# Hydrodynamic model
##
from isaaclab.utils.math import quat_apply, quat_conjugate
from .rigid_body_hydrodynamics import HydrodynamicForceModels
from .thruster_dynamics import (
    ConversionFunctionBasic,
    DynamicsFirstOrder,
    get_thruster_com_and_orientations,
    pwm_to_rotor_speed,
)
class BlueROV2HeavyEnvWindow(BaseEnvWindow):
    """Window manager for the BlueROV2 Heavy environment."""

    def __init__(self, env: BlueROV2HeavyEnv, window_name: str = "IsaacLab"):
        """Initialize the window.

        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)
        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)

@configclass
class BlueROV2HeavyEnvCfg(DirectRLEnvCfg):
    ui_window_class_type = BlueROV2HeavyEnvWindow

    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=2)

    # robot
    robot_cfg: RigidObjectCfg = BLUEROV2_HEAVY_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thruster_cfg = BLUEROV2_HEAVY_THRUSTER_CFG

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4, env_spacing=4.0, replicate_physics=True, clone_in_fabric=True)
    debug_vis = False

    observation_space = 17
    action_space = NUM_THRUSTERS  # 8
    state_space = 0

    # === Sim2Swim-style wrench action (Tier-3, opt-in via Wrench cfg subclass) ===
    # When True, policy output is 6-D normalized wrench (Fx,Fy,Fz,Mx,My,Mz) ∈
    # [-1,1]^6 instead of 8-D per-thruster PWM. Sim uses ArduSub firmware's
    # M_ARDUSUB (wrench→motor) matrix internally so the inside-sim mapping is
    # bit-identical to what mavros /mavros/rc/override drives at deploy time.
    # Integral observation is a separate flag so the strong-current experiment
    # can run clean 17/23-D ablations with the same 6-D action.
    use_wrench_action: bool = False
    use_integral_observation: bool = False
    use_saturation_aware_integral: bool = False
    integral_clip: float = 5.0   # elementwise clip on z_v, z_q
    # Per-step leak factor for z_v, z_q:
    #   z = clip(integral_leak * z + err * dt, ±integral_clip)
    # 1.0 = pure integrator (default, original behaviour). < 1.0 leaks each step;
    # 0.995 @ 60 Hz → ~2.3 s half-life. Train and deploy MUST use the same value
    # — the policy learns z statistics under the leak it was trained with.
    integral_leak: float = 1.0
    anti_windup_motor_margin: float = 1.0e-3
    # Compatibility switches. Existing station-keeping checkpoints keep their
    # historical behavior; new tasks can opt into deterministic cfg seeding and
    # a physics-substep actuator update without changing the frozen policy path.
    legacy_force_seed_zero: bool = True
    use_fixed_step_thruster_dynamics: bool = False
    # env
    decimation = 2
    cap_episode_length = True
    episode_length_s = 3.0
    episode_length_before_reset = None
    use_boundaries = True
    max_auv_x = 7
    max_auv_y = 7
    max_auv_z = 7
    starting_depth = 8
    min_goal_steps = 100
    goal_completion_radius = 0.01
    goal_dims = 4
    eval_mode = False

    # One short, off-centre body-frame force pulse per training episode.
    # Disabled in the legacy task so existing evaluations can keep writing the
    # disturbance buffers directly.
    random_push_enabled: bool = False
    random_push_start_time_range_s: tuple[float, float] = (1.0, 3.0)
    random_push_duration_range_s: tuple[float, float] = (0.1, 0.3)
    random_push_force_range_n: tuple[float, float] = (10.0, 30.0)
    random_push_point_radius_range_m: tuple[float, float] = (0.05, 0.15)

    # One persistent, uniform horizontal current draw per training episode.
    random_current_enabled: bool = False
    random_current_speed_range_m_s: tuple[float, float] = (0.0, 0.0)

    goal_spawn_radius = 2.0
    init_guidance_rate = 0.1
    init_vel_max = 1.0

    # rewards
    rew_scale_terminated = 0.0
    rew_scale_alive = 0.0
    rew_scale_completion = 1000

    # L1-reward weight set rolled back to 0.2 after 2026-05-22 ablation.
    # Bumping to 0.5 sharpened initial transient + push resistance but stuck the
    # post-windup steady state at 0.24m (vs 0.15m for 0.2). Net: 0.2 wins on
    # long-horizon station-keeping; 0.5 wins on instantaneous push rejection.
    # Trade-off is fundamental — not a tuning artifact — and root cause is
    # the integral (z_v, z_q) windup, not the reward weight. See research notes.
    rew_scale_pos = 0.5
    rew_scale_ang = 0.5
    rew_scale_vel = 0.0
    rew_scale_ang_vel = 0.0
    rew_scale_lin_vel = 0.0
    rew_scale_actions = 0.2

    # dynamics  (BlueROV2 Heavy values from clydemcqueen/bluerov2_gz model.sdf)
    com_to_cob_offset = [0.0, 0.0, 0.049]  # COB 49mm above COM, from SDF inertial pose (0,0,0.011)
                                            # vs collision pose (0,0,0.060). Was 0.01 (5x too small).
    water_rho = 997.0       # kg/m^3 (warpauv used 997; SDF used 1000 — 0.3% diff, keep 997)
    water_beta = 0.001306   # Pa s, dynamic viscosity of water @ 50 deg F
    rotor_constant = 3.25e-4  # T200 datasheet @ 16V: 51.5 N @ 398 rad/s → K = T/ω² ≈ 3.25e-4
                              # (WarpAUV used 1e-3 for a Gazebo-tuned non-T200; not applicable here)
    # PWM deadband on the normalized motor command: |cmd| < pwm_deadband → 0 thrust.
    # 0.08 ≈ ±32µs around 1500 (0.08×400), matching the T200 Basic ESC ~±25µs
    # physical deadband. Parameterized so a deadband ablation (env.pwm_deadband=0.0)
    # can test whether this dead region is what floors station-keeping at ~6-7cm.
    pwm_deadband = 0.08
    dyn_time_constant = 0.05      # first-order rotor time constant (s)
    mass = 13.0              # kg, base_link mass from SDF
    volume = 0.01304         # m^3, explicit (not mass/water_rho) so mass and volume stay independent.
                             # Buoyancy/weight = 0.01304*997/13.0 = 1.00007 (essentially neutral).
                             # See domain_randomization.volume_range below for the DR span.

    # Quadratic drag coefficients (Fossen form: F = -k·|v|·v) from
    # clydemcqueen/bluerov2_gz/.../bluerov2_heavy/reference_model.sdf.
    # Switched 2026-05-05 from MuJoCo simplified inertia-derived box to these
    # Heavy-specific empirical coefficients. Linear viscous (Stokes) dropped (SDF=0).
    drag_lin_coeffs = [58.42, 55.137, 124.818]   # x, y, z   (xUabsU, yVabsV, zWabsW)
    drag_ang_coeffs = [4.0, 4.0, 4.0]            # roll, pitch, yaw  (kPabsP, mQabsQ, nRabsR)

    # domain randomization — derived from paper Table II "small-DR" with
    # Heavy-specific tightening:
    #   CoB radius   = 5 cm sphere (paper used 0.25 m; reduced because Heavy's
    #                  nominal CoM↔CoB separation is only 49 mm — 0.25 would
    #                  push CoB below CoM in worst-case samples)
    #   Volume range = [0.01239, 0.01369] m³ → B/W ∈ [0.95, 1.05]. Crosses
    #                  neutral so the policy sees BOTH positive AND negative
    #                  buoyancy during training. Critical: previously [0.0133,
    #                  0.0142] was strictly positive-buoyant (B/W ∈ [1.02, 1.09])
    #                  which baked a "always push down to hover" bias into the
    #                  policy. That bias breaks at the surface (vertical
    #                  thrusters partially in air can't push down).
    #   Mass         = fixed at 13.0 kg (DR only on volume, not mass)
    #   Thruster τ   = 30–80 ms (T200 ESC variation: manufacturing/aging/temp)
    class domain_randomization:
        use_custom_randomization = True
        com_to_cob_offset_radius = 0.05
        volume_range = [0.01239, 0.01369]   # B/W ∈ [0.95, 1.05] — spans neutral
        mass_range = [13.0, 13.0]
        dyn_time_range = [0.03, 0.08]
        # Per-axis scaling on the SDF-derived drag coefficients (linear and angular).
        # ±30% covers typical environmental variation: tether drag, pool size /
        # boundary effects, water current, free-surface, salt vs fresh water.
        # Sampled independently per axis (so e.g. drag_x and drag_y can differ
        # within one env, modeling tether-direction dependence).
        drag_lin_scale_range = [0.7, 1.3]
        drag_ang_scale_range = [0.7, 1.3]


@configclass
class BlueROV2HeavyWrenchCfg(BlueROV2HeavyEnvCfg):
    """Sim2Swim-style 6-D wrench action with integral observation (z_v, z_q).

    Policy output: a ∈ [-1, 1]^6 (Fx, Fy, Fz, Mx, My, Mz) in FLU body frame.
    Sim internally applies firmware-identical mixer:
        motor_cmd = clip(M_ARDUSUB @ a, -1, 1)
    where M_ARDUSUB is ArduSub VECTORED_6DOF mixer (FLU, col Fx Fy Fz Mx My Mz),
    same matrix the firmware uses on mavros /mavros/rc/override input.

    Observation (23-D): [goal_q(4), pos_err_b(3), root_q(4), lin_vel_b(3),
                         ang_vel_b(3), z_v(3), z_q(3)]
    where z_v = ∫ pos_err_b dt, z_q = ∫ imag(q_err) dt (both clipped ±5,
    reset on episode boundary).
    """
    use_wrench_action = True
    use_integral_observation = True
    action_space = 6
    observation_space = 17 + 6   # adds z_v, z_q
    episode_length_s = 6.0
    random_push_enabled = True
    legacy_force_seed_zero = False
    # λ=0.995 at 60 Hz gives a ~2.3 s half-life while clip prevents windup.
    integral_leak = 0.995


@configclass
class BlueROV2HeavyStrongCurrentCfg(BlueROV2HeavyWrenchCfg):
    """Minimal current-randomized tracker with leaky integral observation."""

    observation_space = 17 + 6
    episode_length_s = 10.0
    random_push_enabled = False
    random_current_enabled = True
    random_current_speed_range_m_s = (0.0, 1.0)
    use_fixed_step_thruster_dynamics = True


TRACKER_VARIANTS = ("lts", "current", "current_integral", "current_integral_aw")


def make_strong_current_cfg(variant: str) -> BlueROV2HeavyStrongCurrentCfg:
    """Build one fair 6-D-wrench ablation from the strong-current task."""

    if variant not in TRACKER_VARIANTS:
        raise ValueError(f"unknown tracker variant: {variant}")
    cfg = BlueROV2HeavyStrongCurrentCfg()
    cfg.random_current_enabled = variant != "lts"
    cfg.use_integral_observation = variant in ("current_integral", "current_integral_aw")
    cfg.use_saturation_aware_integral = variant == "current_integral_aw"
    cfg.observation_space = 17 + 6 * int(cfg.use_integral_observation)
    return cfg


class BlueROV2HeavyEnv(DirectRLEnv):
    cfg: BlueROV2HeavyEnvCfg

    def __init__(self, cfg: BlueROV2HeavyEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self.cfg.use_integral_observation and not self.cfg.use_wrench_action:
            raise ValueError("integral observation requires 6-D wrench action")
        if self.cfg.use_saturation_aware_integral and not self.cfg.use_integral_observation:
            raise ValueError("saturation-aware integration requires integral observation")

        # Debug mode?
        self._debug = False

        # Initialize buffers. Action dim depends on cfg.use_wrench_action:
        #   8-D legacy thruster mode → _actions shape (N, 8)
        #   6-D wrench mode          → _actions shape (N, 6); expanded to 8
        #                              motor cmds inside _compute_dynamics.
        self._action_dim = 6 if self.cfg.use_wrench_action else NUM_THRUSTERS
        self._actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
        # Per-environment thrust multiplier.
        # Controlled experiments can lower one channel without changing motor dynamics.
        self._thruster_efficiencies = torch.ones(
            (self.num_envs, NUM_THRUSTERS),
            device=self.device,
        )

        # M_ARDUSUB: ArduSub VECTORED_6DOF wrench→motor mixer (8 x 6), FLU body,
        # col order (Fx, Fy, Fz, Mx, My, Mz). Same matrix the firmware applies
        # to mavros /mavros/rc/override input. Source: ArduPilot
        # AP_Motors/AP_Motors6DOF.cpp; FLU-converted in stonefish/bridge/ardusub_mixer.py.
        # Using this (not sim-geometry W_PINV) makes inside-sim wrench-to-motor
        # bit-identical to deploy, eliminating the cos~0.74 mismatch that
        # Stonefish RESULTS.md identified.
        if self.cfg.use_wrench_action:
            import numpy as np
            M_NED = np.array([
                [   0,    0,  +1.0,    0,  -1.0,  +1.0 ],
                [   0,    0,  -1.0,    0,  -1.0,  -1.0 ],
                [   0,    0,  -1.0,    0,  +1.0,  +1.0 ],
                [   0,    0,  +1.0,    0,  +1.0,  -1.0 ],
                [+1.0, -1.0,    0,  -1.0,    0,    0   ],
                [-1.0, -1.0,    0,  -1.0,    0,    0   ],
                [+1.0, +1.0,    0,  -1.0,    0,    0   ],
                [-1.0, +1.0,    0,  -1.0,    0,    0   ],
            ], dtype=np.float64)
            # NED→FLU sign flip on wrench cols (roll, pitch, yaw, thr, fwd, lat)
            NED_TO_FLU = np.diag([+1, -1, -1, -1, +1, -1]).astype(np.float64)
            M_FLU_OLDCOLS = M_NED @ NED_TO_FLU
            # Reorder cols (roll,pitch,yaw,thr,fwd,lat) -> (Fx,Fy,Fz,Mx,My,Mz)
            M_ARDUSUB = M_FLU_OLDCOLS[:, [4, 5, 3, 0, 1, 2]]   # 8 x 6
            self._M_ARDUSUB = torch.tensor(M_ARDUSUB, dtype=torch.float32, device=self.device)
            self._integral_action_signs = torch.tensor(
                (-1.0, -1.0, 1.0, -1.0, -1.0, -1.0),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self._M_ARDUSUB = None
            self._integral_action_signs = None

        if self.cfg.use_integral_observation:
            # Integral observation states (Sim2Swim 2025: z_v, z_q).
            self._z_v = torch.zeros(self.num_envs, 3, device=self.device)
            self._z_q = torch.zeros(self.num_envs, 3, device=self.device)
            self._integral_last_update_step = torch.full(
                (self.num_envs,), -1, dtype=torch.long, device=self.device
            )
            self._integral_gate = torch.ones(
                (self.num_envs, 6), dtype=torch.bool, device=self.device
            )
        else:
            self._z_v = None
            self._z_q = None
            self._integral_last_update_step = None
            self._integral_gate = None

        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # Optional external disturbance in body-frame N and N·m. It enters the body
        # next to the thruster sum, exactly like an additional thruster would.
        self._disturbance_force_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._disturbance_torque_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._goal = torch.zeros(self.num_envs, self.cfg.goal_dims, device=self.device)
        self._default_root_state = torch.zeros(self.num_envs, 13, device=self.device)
        self._completion_buffer = torch.zeros(self.num_envs, device=self.device)
        self._completed_envs = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._default_env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        self._goal_pos_w = self._default_env_origins # just for visualizations at the moment
        self._step_count = 0
        
        # Get thruster configurations
        self.thruster_com_offsets, self.thruster_quats = get_thruster_com_and_orientations(self.device, self.cfg.thruster_cfg)
        local_thrust_axes = torch.zeros_like(self.thruster_com_offsets)
        local_thrust_axes[:, 2] = 1.0
        self._thruster_directions_b = quat_apply(self.thruster_quats, local_thrust_axes).unsqueeze(0)
        self.thruster_com_offsets = self.thruster_com_offsets.unsqueeze(0)

        if self.cfg.legacy_force_seed_zero:
            torch.manual_seed(0)

        if self.cfg.eval_mode and self.cfg.legacy_force_seed_zero:
            print("Setting manual seed")
            torch.manual_seed(0)

        # Debug visualization
        self.set_debug_vis(self.cfg.debug_vis)

        if self._debug: print("mass: ", list(self._robot.root_physx_view.get_masses()))

        # Get specific information about the AUV
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()

        # todo: get inertias from the model or physx view
        self.inertia_tensors = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float, requires_grad=False)

        # BlueROV2 Heavy inertia (from clydemcqueen/bluerov2_gz model.sdf base_link)
        self.inertia_tensors[:, 0] = 0.26  # ixx
        self.inertia_tensors[:, 1] = 0.23  # iyy
        self.inertia_tensors[:, 2] = 0.37  # izz

        if self.cfg.mass:
            self.masses = torch.full((self.num_envs, 1), self.cfg.mass, device=self.device)
        else:
            self.masses = self._robot.root_physx_view.get_masses()

        # todo: cleaner way to handle this
        if type(self.cfg.com_to_cob_offset) != torch.Tensor:
            self.com_to_cob_offsets = torch.tensor(self.cfg.com_to_cob_offset).repeat(self.num_envs, 1).to(self.device)
        else:
            self.com_to_cob_offsets = self.cfg.com_to_cob_offset.copy()

        if type(self.cfg.volume) != torch.Tensor:
            self.volumes = torch.full((self.num_envs, 1), self.cfg.volume, device=self.device)
        else:
            self.volumes = self.cfg.volume.copy()

        # SDF-style quadratic drag coefficients on device, broadcast to [num_envs, 3]
        self._base_drag_lin_coeffs = torch.tensor(
            self.cfg.drag_lin_coeffs, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self._base_drag_ang_coeffs = torch.tensor(
            self.cfg.drag_ang_coeffs, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        self.drag_lin_coeffs = self._base_drag_lin_coeffs.repeat(self.num_envs, 1)
        self.drag_ang_coeffs = self._base_drag_ang_coeffs.repeat(self.num_envs, 1)
        # World-frame water velocity.  The hot path keeps the historical drag
        # call byte-for-byte when inactive. Current experiments enable the
        # relative-velocity branch explicitly.
        self._water_current_velocity_w = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=torch.float32
        )
        self._water_current_active = False
        self._current_cop_offset_b = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=torch.float32
        )
        self._current_cop_active = False

        self.inertia_tensors_mean = self.inertia_tensors.mean(dim=1, keepdim=True)

        self._random_push_start_step = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._random_push_end_step = torch.zeros_like(self._random_push_start_step)
        self._random_push_force_b = torch.zeros_like(self._disturbance_force_b)
        self._random_push_point_b = torch.zeros_like(self._disturbance_force_b)
        self._random_push_torque_b = torch.zeros_like(self._disturbance_torque_b)

        # Initialize dynamics calculators
        self._init_thruster_dynamics()
        
        # Set initial goals
        self._reset_idx(self._robot._ALL_INDICES)


    def _init_thruster_dynamics(self):
        if type(self.cfg.com_to_cob_offset) != torch.Tensor:
          self.cfg.com_to_cob_offset = torch.tensor(self.cfg.com_to_cob_offset, device=self.device, dtype=torch.float32, requires_grad=False).reshape(1,3).repeat(self.num_envs, 1)

        # get force calculation functions and rotor dynamics models
        self.force_calculation_functions = HydrodynamicForceModels(self.num_envs, self.device, False)
        self.thruster_dynamics = DynamicsFirstOrder(self.num_envs, NUM_THRUSTERS, self.cfg.dyn_time_constant, self.device)
        if self.cfg.use_fixed_step_thruster_dynamics:
            self.thruster_dynamics.configure_fixed_step(self.sim.cfg.dt)
        self.thruster_conversion = ConversionFunctionBasic(self.cfg.rotor_constant)

    def configure_water_current(self, velocities_w: torch.Tensor) -> None:
        """Set the per-environment world-frame current for evaluation."""

        if not self.cfg.eval_mode:
            raise RuntimeError("configured water current requires eval_mode=True")
        velocities_w = torch.as_tensor(
            velocities_w,
            dtype=self._water_current_velocity_w.dtype,
            device=self.device,
        )
        if velocities_w.shape != self._water_current_velocity_w.shape:
            raise ValueError("velocities_w must have shape [num_envs, 3]")
        if not torch.isfinite(velocities_w).all():
            raise ValueError("water-current velocities must be finite")
        if not torch.equal(velocities_w[:, 2], torch.zeros_like(velocities_w[:, 2])):
            raise ValueError("the configured water current must be horizontal")
        self._water_current_velocity_w.copy_(velocities_w)
        self._water_current_active = bool(torch.count_nonzero(velocities_w).item())

    def configure_current_cop_offsets(self, offsets_b: torch.Tensor) -> None:
        """Set paired body-frame current center-of-pressure offsets for evaluation."""

        if not self.cfg.eval_mode:
            raise RuntimeError("configured current CoP offsets require eval_mode=True")
        offsets_b = torch.as_tensor(
            offsets_b,
            dtype=self._current_cop_offset_b.dtype,
            device=self.device,
        )
        if offsets_b.shape != self._current_cop_offset_b.shape:
            raise ValueError("offsets_b must have shape [num_envs, 3]")
        if not torch.isfinite(offsets_b).all():
            raise ValueError("current CoP offsets must be finite")
        self._current_cop_offset_b.copy_(offsets_b)
        self._current_cop_active = bool(torch.count_nonzero(offsets_b).item())

    def _setup_scene(self):
        self.cfg.robot_cfg.init_state = RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, self.cfg.starting_depth))
        self._robot = RigidObject(self.cfg.robot_cfg)
        self.scene.rigid_objects["robot"] = self._robot

        # Hook for small task-specific assets that must be present in env_0
        # before InteractiveScene clones it. Base station-keeping adds nothing.
        self._spawn_preclone_assets()

        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _spawn_preclone_assets(self) -> None:
        """Spawn task-specific assets before environment cloning."""

        return None

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self._debug: print("original actions vec: ", actions)
        if self._debug: print("concatenated actions shape: ", self._actions)

        self._actions[:] = actions
        self._actions[:] = torch.clip(self._actions, -1, 1).to(self.device)
        self._update_random_push()

    def _apply_action(self) -> None:
        self._thrust[:,0,:], self._moment[:,0,:] = self._compute_dynamics(self._actions)
        self._robot.set_external_force_and_torque(self._thrust, self._moment)

    def _get_observations(self) -> dict:
        offset_from_origin_b = quat_apply(quat_conjugate(self._robot.data.root_quat_w), self._default_env_origins - self._robot.data.root_pos_w)

        obs_parts = [
            self._goal,
            offset_from_origin_b,
            self._robot.data.root_quat_w,
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
        ]

        # Sim2Swim integral states: z_v = ∫ pos_err_b dt, z_q = ∫ imag(q_err) dt.
        # q_err sign normalized so scalar part w ≥ 0 (avoids ±q ambiguity flips).
        # Both are leaky, clipped per element to ±integral_clip, and reset to
        # zero on episode boundary. The optional gate additionally pauses axes
        # whose error would push the previous motor command farther into saturation.
        if self.cfg.use_integral_observation:
            dt = self.sim.cfg.dt * self.cfg.decimation
            q_err = math_utils.quat_mul(
                math_utils.quat_conjugate(self._robot.data.root_quat_w), self._goal)
            sign = torch.sign(q_err[:, 0:1])
            sign = torch.where(sign == 0, torch.ones_like(sign), sign)
            q_err = q_err * sign
            clip = self.cfg.integral_clip
            lam = self.cfg.integral_leak
            update = self._integral_last_update_step != self.episode_length_buf
            error_6d = torch.cat((offset_from_origin_b, q_err[:, 1:4]), dim=-1)
            integral_6d = torch.cat((self._z_v, self._z_q), dim=-1)
            if self.cfg.use_saturation_aware_integral:
                integrate = anti_windup_gate(
                    error_6d,
                    integral_6d,
                    self._actions,
                    self._M_ARDUSUB,
                    self._integral_action_signs,
                    self.cfg.anti_windup_motor_margin,
                )
            else:
                integrate = torch.ones_like(error_6d, dtype=torch.bool)
            next_integral = torch.clamp(
                lam * integral_6d + integrate * error_6d * dt,
                -clip,
                clip,
            )
            next_z_v, next_z_q = next_integral[:, :3], next_integral[:, 3:]
            self._z_v = torch.where(update[:, None], next_z_v, self._z_v)
            self._z_q = torch.where(update[:, None], next_z_q, self._z_q)
            self._integral_gate = torch.where(
                update[:, None], integrate, self._integral_gate
            )
            self._integral_last_update_step.copy_(self.episode_length_buf)
            obs_parts.append(self._z_v)
            obs_parts.append(self._z_q)

        obs = torch.cat(obs_parts, dim=-1)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        offsets_from_origin = quat_apply(quat_conjugate(self._robot.data.root_quat_w), self._default_env_origins - self._robot.data.root_pos_w)

        total_reward = _compute_rewards(
            self.cfg.rew_scale_pos,
            self.cfg.rew_scale_ang,
            self.cfg.rew_scale_lin_vel,
            self.cfg.rew_scale_ang_vel,
            self.cfg.rew_scale_actions,
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self.reset_terminated,
            self._robot.data.root_pos_w,
            self._robot.data.root_quat_w,
            self._goal,
            offsets_from_origin,
            self._completed_envs,
            self._actions
        )

        return total_reward

    def _update_random_push(self) -> None:
        """Apply the sampled training pulse for the current per-env control step."""

        # Leave the buffers untouched when disabled or evaluating: hold-push
        # evaluators use them as a manual disturbance injection interface.
        if not self.cfg.random_push_enabled or self.cfg.eval_mode:
            return

        active = (
            (self.episode_length_buf >= self._random_push_start_step)
            & (self.episode_length_buf < self._random_push_end_step)
        )
        self._disturbance_force_b.copy_(
            torch.where(active[:, None], self._random_push_force_b, 0.0)
        )
        self._disturbance_torque_b.copy_(
            torch.where(active[:, None], self._random_push_torque_b, 0.0)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.cap_episode_length:
            time_out = self.episode_length_buf >= self.max_episode_length - 1
        else:
            time_out = torch.zeros(self.num_envs)

        self._step_count = self._step_count + 1

        if self.cfg.episode_length_before_reset:
            if self._step_count == self.cfg.episode_length_before_reset:
                time_out = torch.ones(self.num_envs)

        if self.cfg.use_boundaries:
            out_of_bounds = (
                (torch.abs(self._robot.data.root_pos_w[:, 0] - self.scene.env_origins[:, 0]) > self.cfg.max_auv_x) | 
                (torch.abs(self._robot.data.root_pos_w[:, 1] - self.scene.env_origins[:, 1]) > self.cfg.max_auv_y) | 
                (torch.abs(self._robot.data.root_pos_w[:, 2] - self.cfg.starting_depth) > self.cfg.max_auv_z)
            )
        else:
            out_of_bounds = torch.zeros(self.num_envs)

        return out_of_bounds, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset thruster dynamics state + prevTime for these envs so the first-order
        # filter doesn't see a discontinuous (negative-dt) jump at episode boundary.
        self.thruster_dynamics.reset(env_ids)

        # Zero integral observation states on episode boundary (anti-windup).
        if self.cfg.use_integral_observation:
            self._z_v[env_ids] = 0.0
            self._z_q[env_ids] = 0.0
            self._integral_gate[env_ids] = True
            self._integral_last_update_step[env_ids] = -1
            if self.cfg.use_saturation_aware_integral:
                self._actions[env_ids] = 0.0

        self._reset_random_push(env_ids)

        self._default_root_state[env_ids, :] = self._robot.data.default_root_state[env_ids]
        self._default_root_state[env_ids, :3] += self.scene.env_origins[env_ids]

        self._default_env_origins[env_ids, :] = self._default_root_state[env_ids, :3]

        if not self.cfg.eval_mode:
            # Randomize initial position relative to the origin
            self._default_root_state[env_ids, :3] += self._sample_from_sphere(len(env_ids), self.cfg.goal_spawn_radius)

            # Randomize initial orientation relative to the origin
            # self._default_root_state[env_ids, 3:7] = math_utils.random_orientation(len(env_ids), device=self.device)
            
            # Randomize initial linear and rotational velocities
            # self._default_root_state[env_ids, 7:13] = math_utils.sample_uniform(-self.cfg.init_vel_max, self.cfg.init_vel_max, (len(env_ids), 6), device=self.device)

        self._step_count = 0
        
        # Apply domain randomization
        self._reset_domain(env_ids)

        # Reset goals
        self._reset_goal(env_ids)

        if not self.cfg.eval_mode:
            # Apply guidance (set to goal position and orientation)
            envs_to_guide = math_utils.sample_uniform(0, 1, len(env_ids), self.device) < self.cfg.init_guidance_rate
            env_ids_to_guide = env_ids[envs_to_guide]
            self._default_root_state[env_ids_to_guide, :3] = self._default_env_origins[env_ids_to_guide, :3]
            self._default_root_state[env_ids_to_guide, 3:7] = self._goal[env_ids_to_guide, 0:4]

        self._robot.write_root_pose_to_sim(self._default_root_state[env_ids, :7], env_ids)
        self._robot.write_root_velocity_to_sim(self._default_root_state[env_ids, 7:], env_ids)

    def _reset_random_push(self, env_ids: Sequence[int]) -> None:
        """Clear disturbances and sample one off-centre pulse per training env."""

        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        count = len(ids)
        self._disturbance_force_b[ids] = 0.0
        self._disturbance_torque_b[ids] = 0.0
        if count == 0 or not self.cfg.random_push_enabled or self.cfg.eval_mode:
            return

        control_dt = float(self.sim.cfg.dt * self.cfg.decimation)
        start_lo_s, start_hi_s = self.cfg.random_push_start_time_range_s
        duration_lo_s, duration_hi_s = self.cfg.random_push_duration_range_s
        start_lo = math.ceil(start_lo_s / control_dt)
        start_hi = math.floor(start_hi_s / control_dt)
        duration_lo = math.ceil(duration_lo_s / control_dt)
        duration_hi = math.floor(duration_hi_s / control_dt)

        start_steps = torch.randint(
            start_lo, start_hi + 1, (count,), device=self.device
        )
        duration_steps = torch.randint(
            duration_lo, duration_hi + 1, (count,), device=self.device
        )

        force_direction = torch.randn((count, 3), device=self.device)
        force_direction /= torch.linalg.vector_norm(
            force_direction, dim=-1, keepdim=True
        ).clamp_min(1.0e-6)
        force_magnitude = math_utils.sample_uniform(
            *self.cfg.random_push_force_range_n, (count, 1), self.device
        )
        force_b = force_direction * force_magnitude

        point_direction = torch.randn((count, 3), device=self.device)
        point_direction /= torch.linalg.vector_norm(
            point_direction, dim=-1, keepdim=True
        ).clamp_min(1.0e-6)
        point_radius = math_utils.sample_uniform(
            *self.cfg.random_push_point_radius_range_m, (count, 1), self.device
        )
        point_b = point_direction * point_radius
        torque_b = torch.cross(point_b, force_b, dim=-1)

        self._random_push_start_step[ids] = start_steps
        self._random_push_end_step[ids] = start_steps + duration_steps
        self._random_push_force_b[ids] = force_b
        self._random_push_point_b[ids] = point_b
        self._random_push_torque_b[ids] = torque_b


    # OVERRIDE THIS FUNC TO CHANGE GOAL
    def _reset_goal(self, env_ids: Sequence[int]):
        # Get random orientation
        self._goal[env_ids, 0:4] = math_utils.random_orientation(len(env_ids), device=self.device)

        # Get random yaw orientation with 0 pitch and roll
        # self._goal[env_ids,0:4] = math_utils.random_yaw_orientation(len(env_ids), device=self.device)

        # Get fix RPY
        # rs = torch.zeros(len(env_ids), device=self.device) + 0.0
        # ps = torch.zeros(len(env_ids), device=self.device) + 0.0
        # ys = torch.zeros(len(env_ids), device=self.device) + 0.0
        # self._goal[env_ids,0:4] = math_utils.quat_from_euler_xyz(rs, ps, ys)

    def _reset_domain(self, env_ids: Sequence[int]):
        self.masses[env_ids] = self.masses[env_ids]

        # Randomize COM to COB offset
        if self.cfg.domain_randomization.use_custom_randomization:
            self.com_to_cob_offsets[env_ids] = self.cfg.com_to_cob_offset[env_ids] + self._sample_from_sphere(len(env_ids), self.cfg.domain_randomization.com_to_cob_offset_radius)

        # Randomize volume
        if self.cfg.domain_randomization.use_custom_randomization:
            vol_lower, vol_upper = self.cfg.domain_randomization.volume_range
            self.volumes[env_ids] = math_utils.sample_uniform(vol_lower, vol_upper, self.volumes[env_ids].shape, self.device)

        # Randomize thruster time constant τ
        if self.cfg.domain_randomization.use_custom_randomization:
            tau_lo, tau_hi = self.cfg.domain_randomization.dyn_time_range
            sampled_tau = math_utils.sample_uniform(tau_lo, tau_hi, (len(env_ids),), self.device)
            self.thruster_dynamics.set_tau(env_ids, sampled_tau)

        # Randomize quadratic drag coefficients per-axis (linear + angular).
        if self.cfg.domain_randomization.use_custom_randomization:
            dl_lo, dl_hi = self.cfg.domain_randomization.drag_lin_scale_range
            da_lo, da_hi = self.cfg.domain_randomization.drag_ang_scale_range
            scale_lin = math_utils.sample_uniform(dl_lo, dl_hi, (len(env_ids), 3), self.device)
            scale_ang = math_utils.sample_uniform(da_lo, da_hi, (len(env_ids), 3), self.device)
            self.drag_lin_coeffs[env_ids] = self._base_drag_lin_coeffs * scale_lin
            self.drag_ang_coeffs[env_ids] = self._base_drag_ang_coeffs * scale_ang

        if self.cfg.random_current_enabled and not self.cfg.eval_mode:
            speed_lo, speed_hi = self.cfg.random_current_speed_range_m_s
            if speed_lo < 0.0 or speed_hi < speed_lo:
                raise ValueError("random current speed range must satisfy 0 <= low <= high")
            count = len(env_ids)
            speed = math_utils.sample_uniform(
                speed_lo, speed_hi, (count,), self.device
            )
            heading = 2.0 * torch.pi * torch.rand(count, device=self.device)
            self._water_current_velocity_w[env_ids, 0] = speed * torch.cos(heading)
            self._water_current_velocity_w[env_ids, 1] = speed * torch.sin(heading)
            self._water_current_velocity_w[env_ids, 2] = 0.0
            self._water_current_active = True

    def _sample_from_circle(self, num_env_ids, r):
        sampled_radius = r * torch.sqrt(torch.rand((num_env_ids), device=self.device))
        sampled_theta = torch.rand((num_env_ids), device=self.device) * 2 * 3.14159
        sampled_x = sampled_radius * torch.cos(sampled_theta)
        sampled_y = sampled_radius * torch.sin(sampled_theta)
        return (sampled_x, sampled_y)

    def _sample_from_sphere(self, num_env_ids, r):
        coords = torch.randn((num_env_ids, 3), device=self.device)
        norms = torch.norm(coords, dim=1).unsqueeze(1)
        coords /= norms

        radii = r * torch.pow(torch.rand((num_env_ids, 1), device=self.device), 1/3)

        return radii * coords

    def _compute_dynamics(self, actions) -> tuple[torch.Tensor, torch.Tensor]:
        """ Compute dynamics from actions.
        actions are -1 for full reverse thrust, 1 for full forward thrust - THESE REPRESENT PWM VALUES
        BASED ON LINE 91 of https://gitlab.com/warplab/ros/warpauv/warpauv_simulation/-/blob/master/src/robot_sim_interface.py
        Args:
            actions (torch.Tensor): Actions shape (num_envs, num_actions)

        Returns:
            [torch.Tensor]: Forces sent to the simulation
            [torch.Tensor]: Torques sent to the simulation
        """

        if self._debug: print("actions: ", actions)

        # Wrench mode: actions is 6-D normalized wrench (Fx,Fy,Fz,Mx,My,Mz).
        # Mix to 8 motor PWM via ArduSub firmware matrix (matches deploy exactly).
        if self.cfg.use_wrench_action:
            # [N, 6] @ [6, 8] = [N, 8]
            actions = actions @ self._M_ARDUSUB.t()
            actions = torch.clip(actions, -1.0, 1.0)   # ESC saturation

        motorValues = pwm_to_rotor_speed(actions, self.cfg.pwm_deadband)

        if self._debug: print("motorValues: ", motorValues)

        # New tasks update the first-order actuator once per physics substep.
        # Existing checkpoints retain the historical episode-counter timebase
        # unless their config explicitly opts in.
        if self.cfg.use_fixed_step_thruster_dynamics:
            motorValues = self.thruster_dynamics.step(motorValues, self.sim.cfg.dt)
        else:
            motorValues = self.thruster_dynamics.update(motorValues, self.episode_length_buf * self.sim.cfg.dt)

        # get thruster forces from their speeds using the thruster conversion function 
        motorValues = self.thruster_conversion.convert(motorValues)
        motorValues = motorValues * self._thruster_efficiencies

        # Static local +Z thrust axes are rotated into the body frame once during
        # initialization; only their magnitudes change at each physics substep.
        thruster_forces = self._thruster_directions_b * motorValues.unsqueeze(-1)

        # calculate the thruster torques 
        # T = r x F
        # T (num_envs, num_thrusters_per_env, 3)
        # r (num_thrusters_per_env, 3)
        # F (num_envs, num_thrusters_per_env, 3)
        # it should broadcast r to be (num_envs, num_thrusters_per_env, 3)
        thruster_torques = torch.cross(self.thruster_com_offsets, thruster_forces, dim=-1)

        # now sum together all the forces/torques on each robot
        thruster_forces = torch.sum(thruster_forces, dim=-2) # sum over the thruster indices
        thruster_torques = torch.sum(thruster_torques, dim=-2) # sum over the thruster indices

        # Inject an optional external disturbance.
        thruster_forces = thruster_forces + self._disturbance_force_b
        thruster_torques = thruster_torques + self._disturbance_torque_b

        ## Calculate hydrodynamics
        if self._debug: print("gravity magnitude: ", self._gravity_magnitude) 
        buoyancy_forces, buoyancy_torques = self.force_calculation_functions.calculate_buoyancy_forces(self._robot.data.root_quat_w, self.cfg.water_rho, self.volumes, abs(self._gravity_magnitude), self.com_to_cob_offsets)

        # SDF-style explicit-coefficient quadratic drag (Heavy-specific, replaces
        # WarpAUV's MuJoCo simplified-box model). Linear viscous (Stokes) dropped.
        drag_args = (
            self._robot.data.root_quat_w,
            self._robot.data.root_lin_vel_w,
            self._robot.data.root_ang_vel_w,
            self.drag_lin_coeffs,
            self.drag_ang_coeffs,
        )
        if self._water_current_active or self._current_cop_active:
            current_cop_offset_b = (
                self._current_cop_offset_b if self._current_cop_active else None
            )
            density_forces, density_torques = (
                self.force_calculation_functions.calculate_quadratic_drag_forces_explicit(
                    *drag_args,
                    self._water_current_velocity_w,
                    current_cop_offset_b,
                )
            )
        else:
            density_forces, density_torques = (
                self.force_calculation_functions.calculate_quadratic_drag_forces_explicit(
                    *drag_args
                )
            )

        if self._debug: print("drag forces: ", density_forces)
        if self._debug: print("drag torques: ", density_torques)

        if self._debug: print("buoyancy forces: ", buoyancy_forces)
        if self._debug: print("buoyancy torques: ", buoyancy_torques)

        if self._debug: print("thruster forces: ", thruster_forces)
        if self._debug: print("thruster torques: ", thruster_torques)

        forces = density_forces + buoyancy_forces + thruster_forces
        torques = density_torques + buoyancy_torques + thruster_torques

        if self._debug: print("final forces", forces)
        if self._debug: print("final torques", torques)

        return forces, torques

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.05, 0.05, 0.05)
                # -- goal pose
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "goal_ang_visualizer"):
                marker_cfg = RED_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/goal_ang"
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                self.goal_ang_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "goal_z_ang_visualizer"):
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Command/goal_z_ang"
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                self.goal_z_ang_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "x_b_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                marker_cfg.prim_path = "/Visuals/Command/x_b"
                self.x_b_visualizer = VisualizationMarkers(marker_cfg)

            if not hasattr(self, "z_b_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.markers["arrow"].scale = (0.125, 0.125, 1)
                marker_cfg.prim_path = "/Visuals/Command/z_b"
                self.z_b_visualizer = VisualizationMarkers(marker_cfg)
            
            # set their visibility to true
            self.goal_pos_visualizer.set_visibility(True)
            self.goal_ang_visualizer.set_visibility(True)
            self.goal_z_ang_visualizer.set_visibility(True)
            self.x_b_visualizer.set_visibility(True)
            self.z_b_visualizer.set_visibility(True)

        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

            if hasattr(self, "goal_ang_visualizer"):
                self.goal_ang_visualizer.set_visibility(False)

            if hasattr(self, "goal_z_ang_visualizer"):
                self.goal_z_ang_visualizer.set_visibility(False)

            if hasattr(self, "x_b_visualizer"):
                self.x_b_visualizer.set_visibility(False)
            
            if hasattr(self, "z_b_visualizer"):
                self.z_b_visualizer.set_visibility(False)

    def _rotate_quat_by_euler_xyz(self, q: torch.tensor, x: float|torch.tensor, y: float|torch.tensor, z: float|torch.tensor, device=None):
        # Assumes q has shape [num_envs, 4]
        num_envs = q.shape[0]
        if device == None:
            device = self.device

        if type(x) == float:
            x = torch.zeros(num_envs, device=device) + x

        if type(y) == float:
            y = torch.zeros(num_envs, device=device) + y
        
        if type(z) == float:
            z = torch.zeros(num_envs, device=device) + z

        iq = math_utils.quat_from_euler_xyz(x, y, z)
        return math_utils.quat_mul(q, iq)


    def _debug_vis_callback(self, event):
        # Visualize the goal positions
        # self.goal_pos_visualizer.visualize(translations = self._default_env_origins)
        self.goal_pos_visualizer.visualize(translations = self._goal_pos_w)

        # Visualize goal orientations
        goal_quats_w = self._goal
        ang_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        ang_marker_scales[:, 0] = 1
        self.goal_ang_visualizer.visualize(translations=self._robot.data.root_pos_w, orientations=goal_quats_w, scales=ang_marker_scales)

        # Visualize goal orientations via another axis
        goal_z_quat = self._rotate_quat_by_euler_xyz(goal_quats_w, 0.0, -torch.pi/2, 0.0)
        ang_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        ang_marker_scales[:, 0] = 1
        self.goal_z_ang_visualizer.visualize(translations=self._robot.data.root_pos_w, orientations=goal_z_quat, scales=ang_marker_scales)

        # Visualize current X-direction
        x_w = self._robot.data.root_quat_w
        x_w_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        x_w_marker_scales[:, 0] = 1
        self.x_b_visualizer.visualize(translations=self._robot.data.root_pos_w, orientations=x_w, scales=x_w_marker_scales)

        # Visualize current Z-direction
        z_w_quat = self._rotate_quat_by_euler_xyz(self._robot.data.root_quat_w, 0.0, -torch.pi/2, 0.0)
        z_w_marker_scales = torch.tensor([1, 1, 1]).repeat(self.num_envs, 1)
        z_w_marker_scales[:, 0] = 1
        self.z_b_visualizer.visualize(translations=self._robot.data.root_pos_w, orientations=z_w_quat, scales=z_w_marker_scales)


@torch.jit.script
def quat_dist(q1, q2):
    return 1 - torch.sum(q1*q2, dim=-1)**2

@torch.jit.script
def _compute_rewards(
    rew_scale_pos: float,
    rew_scale_ang: float,
    rew_scale_lin_vel: float,
    rew_scale_ang_vel: float,
    rew_scale_actions: float,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    reset_terminated: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    goal: torch.Tensor,
    offsets_from_origin: torch.Tensor,
    completed_envs: torch.Tensor,
    actions: torch.Tensor,
):

    # Sim2Swim-style L1 reward shape (arXiv 2512.08656): use exp(-||x||) for
    # position and action terms so the gradient stays non-vanishing as ||x||→0.
    # The previous form exp(-||x||²) (Gaussian) had near-zero gradient at small
    # error, capping station-keeping accuracy at ~6 cm. With L1, the gradient
    # near zero is constant w.r.t. unit direction, letting the policy keep
    # tightening to sub-cm. Angle term was already L1 (uses quat_error_magnitude
    # which returns the geodesic angle, not its square). Angular-velocity term
    # follows Sim2Swim's "velocity is squared" convention.
    rew_pos = rew_scale_pos * torch.exp(-1 * torch.norm(offsets_from_origin, dim=1))

    rew_ang = rew_scale_ang * torch.exp(-1 * math_utils.quat_error_magnitude(goal[:,:], root_quat[:,:]))

    rew_ang_vel = rew_scale_ang_vel * torch.exp(-1 * torch.norm(ang_vel, dim=1)**2)

    rew_action = rew_scale_actions * torch.exp(-1 * torch.norm(actions, dim=1))

    total_rew = rew_ang + rew_action + rew_pos + rew_ang_vel
    return total_rew
