#!/usr/bin/env python3
"""Render Isaac Sim stills of the BlueROV2 Heavy tracking task for the paper.

Produces three images:
  fleet.png  - a grid of parallel training environments
  hero.png   - a single vehicle in the underwater scene
  route.png  - the shared A* route with its two obstacles and the current

Run with an interpreter that provides Isaac Sim, for example

    ~/bluerov2/venv/bin/python scripts/capture_isaac_figures.py --output-dir paper/figures/sim
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USD = REPO_ROOT / "bluerov2_heavy" / "data" / "bluerov2_heavy" / "bluerov2_heavy.usd"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "paper" / "figures" / "sim")
parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--subframes", type=int, default=48)
parser.add_argument(
    "--scenes",
    default="fleet,hero,route",
    help="comma-separated subset of fleet,hero,route",
)
args = parser.parse_args()
SCENES = tuple(name.strip() for name in args.scenes.split(",") if name.strip())

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

WATER = (0.035, 0.135, 0.185)
DEEP = (0.015, 0.055, 0.080)


def apply_render_settings(fog_end: float = 26.0) -> None:
    settings = carb.settings.get_settings()
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/omni/replicator/RTSubframes", args.subframes)
    settings.set("/rtx/post/aa/op", 3)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/fog/enabled", True)
    settings.set("/rtx/fog/fogColor", list(WATER))
    settings.set("/rtx/fog/fogColorIntensity", 1.0)
    settings.set("/rtx/fog/fogDistance", 8.0)
    settings.set("/rtx/fog/fogHeight", 200.0)
    settings.set("/rtx/fog/fogStartDist", 0.5)
    settings.set("/rtx/fog/fogEndDist", fog_end)
    settings.set("/rtx/sceneDb/ambientLightColor", list(DEEP))


def make_matte(stage, path: str, color, roughness: float = 0.6) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def bind(prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI(prim).Bind(material)


def place(prim, translate, rotate_z: float = 0.0) -> None:
    # Referenced payloads already carry double-precision xform ops, so reuse that
    # precision instead of letting AddXformOp fall back and warn.
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*translate))
    xform.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(rotate_z)


def add_robot(stage, path: str, translate, rotate_z: float = 0.0):
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(args.usd))
    place(prim, translate, rotate_z)
    return prim


def add_lights(stage, dome_intensity: float = 380.0, sun_intensity: float = 4200.0) -> None:
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(dome_intensity)
    dome.CreateColorAttr(Gf.Vec3f(0.16, 0.44, 0.56))
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(sun_intensity)
    sun.CreateAngleAttr(2.5)
    sun.CreateColorAttr(Gf.Vec3f(0.80, 0.94, 1.0))
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-58.0, 0.0, 35.0))


def add_seabed(stage, size: float = 400.0, height: float = -6.0):
    plane = UsdGeom.Mesh.Define(stage, "/World/Seabed")
    half = size / 2.0
    plane.CreatePointsAttr(
        [
            Gf.Vec3f(-half, -half, height),
            Gf.Vec3f(half, -half, height),
            Gf.Vec3f(half, half, height),
            Gf.Vec3f(-half, half, height),
        ]
    )
    plane.CreateFaceVertexCountsAttr([4])
    plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plane.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    bind(plane.GetPrim(), make_matte(stage, "/World/Looks/Seabed", (0.10, 0.13, 0.12), 0.95))
    return plane


def add_box(stage, path: str, center, half_extents, color=(0.72, 0.30, 0.24)):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    xform.AddScaleOp().Set(Gf.Vec3f(*half_extents))
    bind(cube.GetPrim(), make_matte(stage, path + "_Mat", color, 0.75))
    return cube


def add_tube(stage, path: str, start, end, radius=0.03, color=(0.98, 0.78, 0.20)):
    start_v = Gf.Vec3d(*start)
    end_v = Gf.Vec3d(*end)
    delta = end_v - start_v
    length = delta.GetLength()
    if length < 1e-6:
        return None
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateAxisAttr("Z")
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(length)
    direction = delta / length
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction)
    xform = UsdGeom.Xformable(cylinder.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(start_v + delta * 0.5)
    xform.AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()))
    bind(cylinder.GetPrim(), make_matte(stage, path + "_Mat", color, 0.4))
    return cylinder


def add_arrow(stage, path: str, start, direction, length=1.4, radius=0.045, color=(0.30, 0.80, 0.95)):
    norm = math.sqrt(sum(c * c for c in direction))
    unit = tuple(c / norm for c in direction)
    shaft_end = tuple(start[i] + unit[i] * length * 0.78 for i in range(3))
    tip = tuple(start[i] + unit[i] * length for i in range(3))
    add_tube(stage, path + "_shaft", start, shaft_end, radius, color)
    cone = UsdGeom.Cone.Define(stage, path + "_head")
    cone.CreateAxisAttr("Z")
    cone.CreateRadiusAttr(radius * 2.6)
    cone.CreateHeightAttr(length * 0.22)
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*unit))
    xform = UsdGeom.Xformable(cone.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*[(shaft_end[i] + tip[i]) * 0.5 for i in range(3)]))
    xform.AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()))
    bind(cone.GetPrim(), make_matte(stage, path + "_head_Mat", color, 0.4))


def capture(camera_position, look_at, name: str, focal_length: float = 24.0) -> None:
    camera = rep.create.camera(
        position=camera_position, look_at=look_at, focal_length=focal_length
    )
    render_product = rep.create.render_product(camera, (args.width, args.height))
    writer = rep.WriterRegistry.get("BasicWriter")
    out_dir = args.output_dir / name
    writer.initialize(output_dir=str(out_dir), rgb=True)
    writer.attach([render_product])
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=args.subframes)
    writer.detach()
    render_product.destroy()
    print(f"[capture] wrote {out_dir}")


def add_axes(stage, path: str, origin, length=0.30, radius=0.012):
    colors = ((0.95, 0.32, 0.28), (0.42, 0.82, 0.42), (0.36, 0.62, 0.95))
    for index, axis in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        end = tuple(origin[k] + axis[k] * length for k in range(3))
        add_tube(stage, f"{path}_{index}", origin, end, radius, colors[index])


def reset_stage(dome_intensity: float = 380.0, sun_intensity: float = 4200.0):
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    add_lights(stage, dome_intensity, sun_intensity)
    return stage


args.output_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- fleet ----
if "fleet" in SCENES:
    apply_render_settings(fog_end=34.0)
    stage = reset_stage(dome_intensity=460.0, sun_intensity=3800.0)
    add_seabed(stage, height=-3.2)
    spacing = 2.6
    side = 7
    for i in range(side):
        for j in range(side):
            x = (i - (side - 1) / 2.0) * spacing
            y = (j - (side - 1) / 2.0) * spacing
            z = 0.35 * math.sin(0.9 * i) * math.cos(1.3 * j)
            add_robot(
                stage,
                f"/World/Fleet_{i}_{j}",
                (x, y, z),
                rotate_z=(37.0 * (i * side + j)) % 360.0,
            )
    capture((10.0, -11.0, 5.6), (0.0, 0.0, 0.0), "fleet", focal_length=28.0)

# ----------------------------------------------------------------- hero ----
if "hero" in SCENES:
    apply_render_settings(fog_end=18.0)
    stage = reset_stage(dome_intensity=340.0, sun_intensity=5200.0)
    add_seabed(stage, size=120.0, height=-3.0)
    # Clean plate: current arrows and labels are composited later by
    # scripts/plot_paper_figures.py so that they carry the paper's fonts.
    add_robot(stage, "/World/Robot", (0.0, 0.0, 0.0), rotate_z=22.0)
    capture((1.95, -2.25, 0.80), (0.0, 0.0, -0.02), "hero", focal_length=35.0)

# ---------------------------------------------------------------- route ----
if "route" in SCENES:
    apply_render_settings(fog_end=22.0)
    stage = reset_stage(dome_intensity=400.0, sun_intensity=4600.0)
    add_seabed(stage, size=160.0, height=-1.6)
    route = [
        (0.0, 0.0),
        (1.30, 0.0),
        (2.05, 0.0),
        (2.55, 0.22),
        (2.86, 0.78),
        (2.95, 1.60),
        (3.0, 3.0),
    ]
    for index in range(len(route) - 1):
        start = (route[index][0], route[index][1], 0.0)
        end = (route[index + 1][0], route[index + 1][1], 0.0)
        add_tube(stage, f"/World/Route_{index}", start, end, radius=0.022)
    add_box(stage, "/World/Obstacle", (2.1, 0.9, -0.25), (0.25, 0.25, 0.55))
    add_robot(stage, "/World/Robot", (2.40, 0.06, 0.0), rotate_z=28.0)
    for k in range(4):
        add_arrow(
            stage,
            f"/World/RouteCurrent_{k}",
            (-0.55 + 1.25 * k, -1.35, -0.35),
            (0.0, 1.0, 0.0),
            length=0.7,
            radius=0.02,
        )
    capture((-1.7, -3.1, 2.5), (1.5, 0.9, -0.15), "route", focal_length=30.0)

simulation_app.close()
