"""
BlueROV2 Heavy asset configuration for IsaacLab.

USD generated locally from a minimal URDF + meshes copied from
clydemcqueen/bluerov2_gz (MIT licensed).

Body geometry / inertia / thruster poses come from:
  https://github.com/clydemcqueen/bluerov2_gz/blob/main/models/bluerov2_heavy/model.sdf
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

USD_PATH = os.path.join(os.path.dirname(__file__), "../data/bluerov2_heavy/bluerov2_heavy.usd")

BLUEROV2_HEAVY_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            articulation_enabled=False,
        ),
        copy_from_source=False,
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 5.0),
    ),
)
"""Configuration for the BlueROV2 Heavy."""


# 8 thrusters, body-frame poses from clydemcqueen/bluerov2_gz model.sdf.
#   id 0..3 = vectored (in the horizontal plane, at the corners, 45° yaw)
#   id 4..7 = vertical (4 corners on top deck, pointing up)
# rot is rpy (radians).  Body frame: x-forward, y-left, z-up.
BLUEROV2_HEAVY_THRUSTER_CFG = {
    "thruster1_front_right": {
        "id": 0,
        "position": (0.14, -0.092, 0.0),
        "rot": (-1.571, 1.571, -0.785),
    },
    "thruster2_front_left": {
        "id": 1,
        "position": (0.14, 0.092, 0.0),
        "rot": (-1.571, 1.571, -2.356),
    },
    "thruster3_rear_right": {
        "id": 2,
        "position": (-0.14, -0.092, 0.0),
        "rot": (-1.571, 1.571, 0.785),
    },
    "thruster4_rear_left": {
        "id": 3,
        "position": (-0.14, 0.092, 0.0),
        "rot": (-1.571, 1.571, 2.356),
    },
    "thruster5_vert_front_right": {
        "id": 4,
        "position": (0.118, -0.215, 0.064),
        "rot": (0.0, 0.0, 0.0),
    },
    "thruster6_vert_front_left": {
        "id": 5,
        "position": (0.118, 0.215, 0.064),
        "rot": (0.0, 0.0, 0.0),
    },
    "thruster7_vert_rear_right": {
        "id": 6,
        "position": (-0.118, -0.215, 0.064),
        "rot": (0.0, 0.0, 0.0),
    },
    "thruster8_vert_rear_left": {
        "id": 7,
        "position": (-0.118, 0.215, 0.064),
        "rot": (0.0, 0.0, 0.0),
    },
}
"""8-thruster configuration for BlueROV2 Heavy (vectored × 4 + vertical × 4)."""
