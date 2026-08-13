#!/usr/bin/env python3
"""Build every figure used by paper/main_zh.tex from the recorded JSON results.

    ~/bluerov2/venv/bin/python scripts/plot_paper_figures.py            # all figures
    ~/bluerov2/venv/bin/python scripts/plot_paper_figures.py --only fixed overload

Inputs are the frozen evaluation summaries under ``outputs/`` plus the Isaac Sim
stills written by ``scripts/capture_isaac_figures.py``; outputs are vector PDFs
under ``paper/figures/``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, Rectangle

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / "paper" / "figures"
PAPER = REPO / "outputs" / "paper"
FORMAL_AW = REPO / "outputs" / "formal_aw" / "test"
LOGS = REPO / "logs" / "rsl_rl"
FONT_CACHE = REPO / "build" / "fonts"

COLUMN = 3.45
DOUBLE = 7.16

METHODS = {
    "lts_mlp": ("MLP（无海流）", "#9AA3AD", "-"),
    "current_mlp": ("MLP（含海流）", "#E0A03C", "-"),
    "integral_mlp": ("MLP（普通积分）", "#3B6EA8", "-"),
    "integral_gru": ("GRU（普通积分）", "#8FB4D9", "--"),
    "aw_mlp": ("MLP（条件积分）", "#C0392B", "-"),
    "pi": ("PI", "#2E8B57", "-."),
    "pi_aw": ("PI（条件积分）", "#2E8B57", ":"),
}


def ensure_cjk_font() -> str:
    """Register the Simplified-Chinese face of the Noto CJK collection."""
    from fontTools.ttLib import TTCollection

    wanted = "Noto Serif CJK SC"
    for font in font_manager.fontManager.ttflist:
        if font.name == wanted:
            return wanted
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    cached = FONT_CACHE / "NotoSerifCJKsc-Regular.otf"
    if not cached.is_file():
        source = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
        if not source.is_file():
            return "sans-serif"
        collection = TTCollection(str(source), lazy=False)
        for font in collection.fonts:
            if font["name"].getDebugName(1) == wanted:
                font.save(str(cached))
                break
        else:
            return "sans-serif"
    font_manager.fontManager.addfont(str(cached))
    return font_manager.FontProperties(fname=str(cached)).get_name()


FAMILY = ensure_cjk_font()
plt.rcParams.update(
    {
        "font.family": FAMILY,
        "mathtext.fontset": "dejavuserif",
        "axes.unicode_minus": False,
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.35,
        "grid.alpha": 0.35,
        "lines.linewidth": 1.2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
    }
)


# ----------------------------------------------------------------- helpers ---
def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seed_files(*parts) -> list[Path]:
    return sorted(Path(PAPER, *parts).glob("seed*.json"))


def mean_std(values):
    values = np.asarray(values, dtype=float)
    std = values.std(ddof=1) if values.size > 1 else np.zeros(values.shape[1:])
    return values.mean(axis=0), std


def per_speed(result: dict, key: str) -> dict[float, float]:
    grouped = defaultdict(list)
    for condition in result["conditions"]:
        grouped[condition["speed_m_s"]].append(condition[key])
    return {speed: float(np.mean(v)) for speed, v in grouped.items()}


def style(name: str):
    label, color, dash = METHODS[name]
    return dict(label=label, color=color, linestyle=dash)


def finish(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    target = FIGURES / f"{name}.pdf"
    fig.savefig(target, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"[figure] {target.relative_to(REPO)}")


# ---------------------------------------------------------------- overview ---
def figure_overview() -> None:
    fleet = FIGURES / "sim" / "fleet.png"
    hero = FIGURES / "sim" / "hero.png"
    if not fleet.is_file() or not hero.is_file():
        print("[skip] overview: run scripts/capture_isaac_figures.py first")
        return

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.30), gridspec_kw={"wspace": 0.03})
    fleet_image = mpimg.imread(fleet)[80:1010, 150:1730]
    hero_image = mpimg.imread(hero)[190:895, 220:1420]

    axes[0].imshow(fleet_image)
    axes[0].set_title("(a) 2048 个并行训练环境（示意渲染 49 个）", pad=3)
    axes[1].imshow(hero_image)
    axes[1].set_title("(b) 六自由度位姿保持与持续海流", pad=3)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#8A9099")

    height, width = hero_image.shape[:2]
    for index in range(4):
        y = 0.28 + 0.16 * index
        axes[1].add_patch(
            FancyArrow(
                0.03 * width,
                y * height,
                0.22 * width,
                0.0,
                width=0.005 * height,
                head_width=0.024 * height,
                head_length=0.026 * width,
                length_includes_head=True,
                color="#2E86AB",
                alpha=0.85,
            )
        )
    axes[1].text(
        0.035 * width,
        0.20 * height,
        r"海流 $\vec{u}_c$",
        color="#1F5F7A",
        fontsize=7.0,
        ha="left",
    )
    axes[1].annotate(
        "8 推进器 / 6 维广义力",
        xy=(0.47 * width, 0.47 * height),
        xytext=(0.60 * width, 0.93 * height),
        color="#2B2B2B",
        fontsize=7.0,
        ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#2B2B2B", lw=0.7),
    )
    finish(fig, "overview")


# ------------------------------------------------------------------- fixed ---
def figure_fixed() -> None:
    learned = ("lts_mlp", "current_mlp", "integral_mlp", "integral_gru", "aw_mlp")
    speeds = [0.0, 0.4, 0.8, 1.0, 1.2]

    fig = plt.figure(figsize=(DOUBLE, 2.25))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.82], wspace=0.34)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), None]
    polar = fig.add_subplot(grid[0, 2], projection="polar")

    for metric, axis, ylabel in (
        ("position_steady_mean_m", axes[0], "稳态位置误差 (m)"),
        ("attitude_steady_mean_rad", axes[1], "稳态姿态误差 (rad)"),
    ):
        for name in learned:
            files = seed_files("test_bank_4042", "fixed", name)
            curves = np.array([[per_speed(load(f), metric)[s] for s in speeds] for f in files])
            mean, std = mean_std(curves)
            axis.plot(speeds, mean, marker="o", markersize=2.6, **style(name))
            axis.fill_between(speeds, mean - std, mean + std, color=METHODS[name][1], alpha=0.13, lw=0)
        for name in ("pi",):
            values = per_speed(load(PAPER / "test_bank_4042" / "fixed" / f"{name}.json"), metric)
            axis.plot(speeds, [values[s] for s in speeds], marker="s", markersize=2.4, **style(name))
        axis.set_yscale("log")
        axis.set_xlabel("海流速度 (m/s)")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both")
        axis.set_xticks(speeds)

    axes[0].set_title("(a) 位置误差", pad=4)
    axes[1].set_title("(b) 姿态误差", pad=4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.13),
        fontsize=6.6,
        columnspacing=1.2,
    )

    directions = [0, 45, 90, 135, 180, 225, 270, 315]
    for name in ("current_mlp", "integral_mlp", "aw_mlp"):
        files = seed_files("test_bank_4042", "fixed", name)
        values = []
        for path in files:
            result = load(path)
            row = {
                c["direction_deg"]: c["position_steady_mean_m"]
                for c in result["conditions"]
                if c["speed_m_s"] == 1.2
            }
            values.append([row[d] for d in directions])
        mean = np.mean(values, axis=0)
        angles = np.radians(directions + [directions[0]])
        polar.plot(angles, np.append(mean, mean[0]), marker="o", markersize=2.2, **style(name))
    result = load(PAPER / "test_bank_4042" / "fixed" / "pi.json")
    row = {c["direction_deg"]: c["position_steady_mean_m"] for c in result["conditions"] if c["speed_m_s"] == 1.2}
    mean = np.array([row[d] for d in directions])
    polar.plot(np.radians(directions + [directions[0]]), np.append(mean, mean[0]), lw=1.0, **style("pi"))

    polar.set_title("(c) 1.2 m/s 下位置误差\n随海流方向的分布 (m)", pad=6, fontsize=7.5)
    polar.set_theta_zero_location("N")
    polar.set_theta_direction(-1)
    polar.set_thetagrids(directions, [f"{d}°" for d in directions])
    polar.set_rlabel_position(67.5)
    polar.set_rticks([0.04, 0.08, 0.12])
    polar.set_yticklabels(["0.04", "0.08", "0.12"], fontsize=5.4, color="#4C5158")
    for label in polar.get_yticklabels():  # keep the radial ticks readable over the curves
        label.set_bbox(dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.6))
    polar.tick_params(axis="x", pad=-3.0, labelsize=5.8)
    polar.tick_params(axis="y", labelsize=5.4)
    polar.grid(alpha=0.35, lw=0.35)
    finish(fig, "fixed_sweep")


# ---------------------------------------------------------------- overload ---
def figure_overload() -> None:
    groups = {
        name: [load(path)["time_series"] for path in seed_files("overload_release", name)]
        for name in ("integral_mlp", "aw_mlp")
    }
    time = np.asarray(groups["integral_mlp"][0]["time_s"])

    panels = (
        ("position_error_m", "位置误差 (m)"),
        ("integral_norm", "积分范数"),
        ("integral_gate_block_rate", "暂停积分比例"),
        ("motor_saturation_rate", "推进器饱和率"),
    )
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(COLUMN, 3.55), sharex=True, gridspec_kw={"hspace": 0.16}
    )
    for axis, (metric, ylabel) in zip(axes, panels):
        axis.axvspan(0.0, 6.0, color="#4C79A8", alpha=0.07, lw=0)
        for name, traces in groups.items():
            values = np.array([trace[metric] for trace in traces])
            mean, std = mean_std(values)
            axis.plot(time, mean, **style(name))
            axis.fill_between(time, mean - std, mean + std, color=METHODS[name][1], alpha=0.15, lw=0)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.axvline(6.0, color="#444444", linestyle="--", lw=0.7)
        axis.margins(x=0.01)
    axes[0].text(
        3.0, axes[0].get_ylim()[1] * 0.94, "1.4 m/s", ha="center", va="top", fontsize=6.4, color="#1F5F7A"
    )
    axes[0].text(
        12.0, axes[0].get_ylim()[1] * 0.94, "0.6 m/s", ha="center", va="top", fontsize=6.4, color="#1F5F7A"
    )
    axes[0].legend(loc="lower right", ncol=1, fontsize=6.2)
    axes[2].set_ylim(bottom=-0.02)
    axes[3].set_ylim(bottom=-0.02)
    axes[-1].set_xlabel("时间 (s)")
    finish(fig, "overload_release")


# ---------------------------------------------------------------- headline ---
def figure_headline() -> None:
    """Three panels carrying the paper's value proposition."""
    scenarios = (
        ("fixed", "恒定流", "position_steady_mean_m"),
        ("sine", "正弦变速", "position_rms_m"),
        ("turn", "$90^\\circ$ 转向", "position_rms_m"),
        ("turbulence", "随机海流", "position_rms_m"),
    )
    controllers = ("pi", "integral_mlp", "aw_mlp")

    fig = plt.figure(figsize=(DOUBLE, 2.35))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.95], wspace=0.30)
    bar_axis = fig.add_subplot(grid[0, 0])
    trace_axis = fig.add_subplot(grid[0, 1])
    envelope_axis = fig.add_subplot(grid[0, 2])

    positions = np.arange(len(scenarios))
    width = 0.26
    values = {}
    for index, name in enumerate(controllers):
        means, errors = [], []
        for scenario, _, metric in scenarios:
            files = seed_files("test_bank_4042", scenario, name)
            if files:
                samples = [load(f)["aggregate"][metric] for f in files]
            else:
                samples = [load(PAPER / "test_bank_4042" / scenario / f"{name}.json")["aggregate"][metric]]
            means.append(float(np.mean(samples)))
            errors.append(float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0)
        values[name] = means
        bar_axis.bar(
            positions + (index - 1) * width,
            means,
            width,
            yerr=errors,
            capsize=1.6,
            color=METHODS[name][1],
            alpha=0.9,
            label=METHODS[name][0],
            error_kw=dict(lw=0.6, capthick=0.6, ecolor="#3A3A3A"),
        )
    bar_axis.set_yscale("log")
    bar_axis.set_ylim(0.004, 0.9)
    bar_axis.set_xticks(positions, [s[1] for s in scenarios], fontsize=6.2)
    bar_axis.set_ylabel("位置误差 (m)")
    bar_axis.set_title("(a) 四类海流工况下的位置误差", pad=4)
    bar_axis.grid(True, axis="y", which="major")
    bar_axis.set_axisbelow(True)
    growth_pi = values["pi"][2] / values["pi"][0]
    growth_aw = values["aw_mlp"][2] / values["aw_mlp"][0]
    bar_axis.text(
        positions[2] - width,
        values["pi"][2] * 1.13,
        f"$\\times${growth_pi:.0f}",
        ha="center",
        fontsize=6.6,
        color="#1F6B45",
    )
    bar_axis.text(
        positions[2] + width,
        values["aw_mlp"][2] * 1.45,
        f"$\\times${growth_aw:.1f}",
        ha="center",
        fontsize=6.6,
        color="#8C2E24",
    )

    groups = {
        "pi": [load(PAPER / "overload_release" / "pi.json")["time_series"]],
        "integral_mlp": [load(f)["time_series"] for f in seed_files("overload_release", "integral_mlp")],
        "aw_mlp": [load(f)["time_series"] for f in seed_files("overload_release", "aw_mlp")],
    }
    time = np.asarray(groups["aw_mlp"][0]["time_s"])
    trace_axis.axvspan(0.0, 6.0, color="#4C79A8", alpha=0.07, lw=0)
    for name, traces in groups.items():
        series = np.array([trace["position_error_m"] for trace in traces])
        mean, std = mean_std(series)
        trace_axis.plot(time, mean, **style(name))
        if len(traces) > 1:
            trace_axis.fill_between(time, mean - std, mean + std, color=METHODS[name][1], alpha=0.15, lw=0)
    trace_axis.axvline(6.0, color="#444444", linestyle="--", lw=0.7)
    trace_axis.set_xlabel("时间 (s)")
    trace_axis.set_ylabel("位置误差 (m)")
    trace_axis.set_title("(b) 强流撤除后的恢复", pad=4)
    trace_axis.grid(True)
    trace_axis.margins(x=0.01)
    trace_axis.set_ylim(bottom=0.0)
    top = trace_axis.get_ylim()[1]
    trace_axis.text(3.0, 0.02 * top, "1.4 m/s", ha="center", fontsize=6.2, color="#1F5F7A")
    trace_axis.text(13.0, 0.93 * top, "0.6 m/s", ha="center", fontsize=6.2, color="#1F5F7A")

    speeds = [0.0, 0.4, 0.8, 1.0, 1.2, 1.3]
    for name, kind in (("integral_mlp", "baseline"), ("aw_mlp", "aw")):
        files = sorted(FORMAL_AW.glob(f"full_capacity/seed*/{kind}.json"))
        curves = np.array([[per_speed(load(f), "position_steady_mean_m")[s] for s in speeds] for f in files])
        mean, std = mean_std(curves)
        envelope_axis.plot(speeds, mean, marker="o", markersize=2.6, **style(name))
        envelope_axis.fill_between(speeds, mean - std, mean + std, color=METHODS[name][1], alpha=0.14, lw=0)
    envelope_axis.axhline(0.05, color="#4C5158", lw=0.8, linestyle=(0, (3, 2)))
    envelope_axis.text(0.02, 0.0525, "5 cm 精度线", fontsize=6.2, color="#4C5158")
    for crossing, color in ((0.88, METHODS["integral_mlp"][1]), (1.30, METHODS["aw_mlp"][1])):
        envelope_axis.plot([crossing, crossing], [0.0, 0.05], color=color, lw=0.7, linestyle=(0, (1, 1.6)))
    envelope_axis.annotate(
        "",
        xy=(1.30, 0.0105),
        xytext=(0.88, 0.0105),
        arrowprops=dict(arrowstyle="-|>", color="#8C2E24", lw=0.9),
    )
    envelope_axis.text(1.09, 0.0125, "上限 $+0.4$ m/s", ha="center", fontsize=6.2, color="#8C2E24")
    envelope_axis.set_xlabel("海流速度 (m/s)")
    envelope_axis.set_ylabel("稳态位置误差 (m)")
    envelope_axis.set_title("(c) 可跟踪的最大海流", pad=4)
    envelope_axis.set_ylim(0.0, 0.085)
    envelope_axis.grid(True)

    fig.legend(
        handles=[Line2D([], [], color=METHODS[n][1], linestyle=METHODS[n][2], lw=1.4) for n in controllers],
        labels=[METHODS[n][0] for n in controllers],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.19),
        fontsize=6.8,
        columnspacing=1.6,
    )
    finish(fig, "headline")


# --------------------------------------------------------------- mechanism ---
def figure_mechanism() -> None:
    groups = {
        name: [load(path)["time_series"] for path in seed_files("overload_release", name)]
        for name in ("integral_mlp", "aw_mlp")
    }
    time = np.asarray(groups["integral_mlp"][0]["time_s"])
    panels = (
        ("integral_norm", "积分范数"),
        ("integral_gate_block_rate", "暂停积分比例"),
        ("motor_saturation_rate", "推进器饱和率"),
    )
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(COLUMN, 2.75), sharex=True, gridspec_kw={"hspace": 0.16}
    )
    for axis, (metric, ylabel) in zip(axes, panels):
        axis.axvspan(0.0, 6.0, color="#4C79A8", alpha=0.07, lw=0)
        for name, traces in groups.items():
            series = np.array([trace[metric] for trace in traces])
            mean, std = mean_std(series)
            axis.plot(time, mean, **style(name))
            axis.fill_between(time, mean - std, mean + std, color=METHODS[name][1], alpha=0.15, lw=0)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.axvline(6.0, color="#444444", linestyle="--", lw=0.7)
        axis.margins(x=0.01)
    axes[0].legend(loc="upper right", fontsize=6.2)
    axes[1].set_ylim(bottom=-0.02)
    axes[2].set_ylim(bottom=-0.02)
    axes[-1].set_xlabel("时间 (s)")
    finish(fig, "mechanism")


# ---------------------------------------------------------------- sim2sim ---
def figure_sim2sim() -> None:
    """Same ablation, two physics engines."""
    stonefish_root = REPO / "outputs" / "sim2sim"
    if not stonefish_root.is_dir():
        print("[skip] sim2sim: no Stonefish results")
        return

    isaac_speeds = [0.4, 0.8, 1.2]
    stonefish_speeds = [0.1, 0.2, 0.3]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.62, 2.05), gridspec_kw={"wspace": 0.30})

    for name in ("integral_mlp", "aw_mlp"):
        curves = np.array(
            [
                [per_speed(load(f), "position_steady_mean_m")[s] for s in isaac_speeds]
                for f in seed_files("test_bank_4042", "fixed", name)
            ]
        )
        mean, std = mean_std(curves)
        axes[0].errorbar(
            isaac_speeds, mean, yerr=std, marker="o", markersize=2.8,
            capsize=1.8, elinewidth=0.7, capthick=0.7, **style(name)
        )

    grouped = defaultdict(lambda: defaultdict(list))
    for path in sorted(stonefish_root.glob("*.json")):
        result = load(path)
        if result["controller"] != "policy":
            continue
        key = "aw_mlp" if result["variant"].endswith("_aw") else "integral_mlp"
        grouped[key][result["current_speed_m_s"]].append(
            result["aggregate"]["position_steady_mean_m"]
        )
    for name in ("integral_mlp", "aw_mlp"):
        mean = np.array([np.mean(grouped[name][s]) for s in stonefish_speeds])
        std = np.array([np.std(grouped[name][s], ddof=1) for s in stonefish_speeds])
        axes[1].errorbar(
            stonefish_speeds, mean, yerr=std, marker="s", markersize=2.8,
            capsize=1.8, elinewidth=0.7, capthick=0.7, **style(name)
        )

    axes[0].set_title("(a) Isaac Lab", pad=4)
    axes[1].set_title("(b) Stonefish", pad=4)
    axes[0].set_xticks(isaac_speeds)
    axes[1].set_xticks(stonefish_speeds)
    for axis, note in zip(axes, ("降低 31–33%", "降低 35–41%")):
        axis.set_xlabel("海流速度 (m/s)")
        axis.set_ylabel("稳态位置误差 (m)")
        axis.grid(True)
        axis.set_ylim(bottom=0.0)
        axis.text(0.5, 0.93, note, transform=axis.transAxes, ha="center", va="top",
                  fontsize=6.4, color="#8C2E24")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.16), fontsize=6.8, columnspacing=1.6)
    finish(fig, "sim2sim")


# ---------------------------------------------------------------- capacity ---
def figure_capacity() -> None:
    speeds = [0.8, 1.0, 1.2, 1.3, 1.4, 1.5]
    sources = {"integral_mlp": "baseline", "aw_mlp": "aw"}
    fig, axis = plt.subplots(figsize=(COLUMN, 2.10))
    saturation_axis = axis.twinx()

    for name, kind in sources.items():
        files = sorted(FORMAL_AW.glob(f"full_capacity/seed*/{kind}.json"))
        errors = np.array([[per_speed(load(f), "position_steady_mean_m")[s] for s in speeds] for f in files])
        rates = np.array([[per_speed(load(f), "motor_saturation_rate")[s] for s in speeds] for f in files])
        for curve in errors:  # per-seed spread reads better than a log-scale error bar
            axis.plot(speeds, curve, color=METHODS[name][1], lw=0.5, alpha=0.35)
        axis.plot(speeds, errors.mean(axis=0), marker="o", markersize=2.8, **style(name))
        saturation_axis.plot(
            speeds, rates.mean(axis=0), color=METHODS[name][1], linestyle=":", lw=1.0, marker="^", markersize=2.4
        )

    axis.axvspan(1.35, 1.55, color="#8A9099", alpha=0.13, lw=0)
    axis.text(1.45, 0.62, "执行器边界", color="#4C5158", fontsize=6.4, ha="center")
    axis.set_yscale("log")
    axis.set_xlim(0.75, 1.55)
    axis.set_ylim(0.008, 1.4)
    axis.set_xlabel("海流速度 (m/s)")
    axis.set_ylabel("稳态位置误差 (m)")
    saturation_axis.set_ylabel("推进器饱和率（点线）")
    saturation_axis.set_ylim(0.0, 0.22)
    saturation_axis.tick_params(axis="y", labelsize=6.8)
    axis.grid(True, which="major")
    axis.legend(loc="upper left", fontsize=6.4)
    finish(fig, "capacity")


# ------------------------------------------------------------- sensitivity ---
def figure_sensitivity() -> None:
    conditions = [
        ("名义模型", None),
        ("推力 ×0.85", "thrust_085"),
        ("阻力 ×1.30", "drag_130"),
        ("电压 14 V", "battery_14"),
    ]
    fig, axis = plt.subplots(figsize=(COLUMN, 2.05))
    width = 0.36
    positions = np.arange(len(conditions))

    summary = {}
    for name in ("integral_mlp", "aw_mlp"):
        means, stds = [], []
        for _, folder in conditions:
            if folder is None:
                files = seed_files("test_bank_4042", "fixed", name)
                values = [
                    np.mean([per_speed(load(f), "position_steady_mean_m")[s] for s in (0.8, 1.2)])
                    for f in files
                ]
            else:
                files = seed_files("sensitivity", folder, name)
                values = [np.mean(list(per_speed(load(f), "position_steady_mean_m").values())) for f in files]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)))
        summary[name] = np.array(means)
        offset = -width / 2 if name == "integral_mlp" else width / 2
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=stds,
            capsize=2.0,
            color=METHODS[name][1],
            alpha=0.9,
            label=METHODS[name][0],
            error_kw=dict(lw=0.7, capthick=0.7),
        )

    reduction = 1.0 - summary["aw_mlp"] / summary["integral_mlp"]
    for index, value in enumerate(reduction):
        axis.text(
            positions[index],
            summary["integral_mlp"][index] * 1.14,
            f"−{value * 100:.0f}%",
            ha="center",
            fontsize=6.4,
            color="#8C2E24",
        )
    axis.set_xticks(positions, [c[0] for c in conditions], fontsize=6.6)
    axis.set_ylabel("位置误差 (m)")
    axis.set_ylim(0.0, 0.135)
    axis.grid(True, axis="y")
    axis.set_axisbelow(True)
    axis.legend(loc="upper left", fontsize=6.4)
    finish(fig, "sensitivity")


# ------------------------------------------------------------------- astar ---
def figure_astar() -> None:
    """Column-width layout: the two routes on top, cross-track error below."""
    traces_root = PAPER / "astar_traces"
    if not traces_root.is_dir():
        print("[skip] astar: no recorded traces")
        return

    order = ("lts_mlp", "integral_mlp", "aw_mlp", "pi")
    fig = plt.figure(figsize=(COLUMN, 3.30))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 0.92], width_ratios=[0.92, 1.42], hspace=0.55, wspace=0.34
    )
    route_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]

    for axis, route, title in zip(route_axes, ("turn", "zigzag"), ("(a) 直角路线", "(b) S 形路线")):
        reference = None
        for name in order:
            path = traces_root / route / f"{name}.json"
            if not path.is_file():
                continue
            result = load(path)
            reference = np.asarray(result["path_xy_m"])
            xy = np.asarray(result["trace"]["replicate_xy_m"][0])
            axis.plot(xy[:, 0], xy[:, 1], lw=0.9, **style(name))
        if reference is None:
            continue
        axis.plot(
            reference[:, 0], reference[:, 1], color="#2B2B2B", lw=0.8,
            linestyle=(0, (4, 2)), label="A* 参考", zorder=4,
        )
        result = load(traces_root / route / "aw_mlp.json")
        for center, half in zip(result["obstacle_centers_local_m"], result["obstacle_half_extents_m"]):
            axis.add_patch(
                Rectangle(
                    (center[0] - half[0], center[1] - half[1]), 2 * half[0], 2 * half[1],
                    facecolor="#9AA3AD", edgecolor="#5C6169", alpha=0.55, lw=0.5, zorder=5,
                )
            )
        axis.set_title(title, pad=3, fontsize=7.2)
        axis.set_xlabel("x (m)", labelpad=1.5)
        axis.set_ylabel("y (m)", labelpad=1.5)
        axis.set_aspect("equal")
        axis.grid(True)
        axis.tick_params(labelsize=6.0)
    route_axes[0].annotate(
        "", xy=(0.20, 0.92), xytext=(0.20, 0.62), xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="#2E86AB", lw=0.9),
    )
    route_axes[0].text(0.30, 0.70, "海流", transform=route_axes[0].transAxes,
                       fontsize=6.0, color="#1F5F7A")

    bar_axis = fig.add_subplot(grid[1, :])
    routes = ("turn", "zigzag")
    controllers = ("pi", "integral_mlp", "aw_mlp")
    positions = np.arange(len(routes))
    width = 0.26

    def route_values(name, route, metric):
        files = seed_files("astar", route, name)
        if files:
            return [load(f)["aggregate"][metric] for f in files]
        return [load(PAPER / "astar" / route / f"{name}.json")["aggregate"][metric]]

    for index, name in enumerate(controllers):
        rms = [float(np.mean(route_values(name, r, "cross_track_rms_m"))) for r in routes]
        err = [
            float(np.std(route_values(name, r, "cross_track_rms_m"), ddof=1))
            if len(route_values(name, r, "cross_track_rms_m")) > 1 else 0.0
            for r in routes
        ]
        p95 = [float(np.mean(route_values(name, r, "cross_track_p95_m"))) for r in routes]
        offsets = positions + (index - 1) * width
        bar_axis.bar(
            offsets, rms, width, yerr=err, capsize=1.6, color=METHODS[name][1], alpha=0.9,
            label=METHODS[name][0], error_kw=dict(lw=0.6, capthick=0.6, ecolor="#3A3A3A"),
        )
        bar_axis.plot(offsets, p95, linestyle="none", marker="_", markersize=6.0,
                      markeredgewidth=1.1, color="#2B2B2B")
    bar_axis.set_xticks(positions, ("直角路线", "S 形路线"), fontsize=6.6)
    bar_axis.set_ylabel("横向误差 (m)", labelpad=1.5)
    bar_axis.set_title("(c) 横向误差 RMS（柱）与 P95（横线）", pad=3, fontsize=7.2)
    bar_axis.set_ylim(0.0, 0.185)
    bar_axis.grid(True, axis="y")
    bar_axis.set_axisbelow(True)
    bar_axis.tick_params(labelsize=6.0)

    handles, labels_text = route_axes[0].get_legend_handles_labels()
    handles.append(
        Line2D([], [], linestyle="none", marker="_", markersize=6.0, markeredgewidth=1.1, color="#2B2B2B")
    )
    labels_text.append("P95")
    fig.legend(handles, labels_text, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.10), fontsize=6.2, columnspacing=1.0)
    finish(fig, "astar")


# ---------------------------------------------------------------- training ---
def figure_training() -> None:
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("[skip] training: tensorboard is not available")
        return

    # The no-current variant trains with the current disabled, so its return is
    # measured on a different task and is not comparable; it is left out.
    runs = {
        "current_mlp": "bluerov2_strong_current_current_mlp",
        "integral_mlp": "bluerov2_strong_current_current_integral_mlp",
        "integral_gru": "bluerov2_strong_current_current_integral_gru",
        "aw_mlp": "bluerov2_strong_current_current_integral_aw_mlp",
    }
    grid = np.arange(0, 1500, 10)
    fig, axis = plt.subplots(figsize=(COLUMN, 2.15))
    for name, folder in runs.items():
        curves = []
        for directory in sorted((LOGS / folder).glob("*")):
            events = sorted(directory.glob("events*"))
            if not events:
                continue
            accumulator = event_accumulator.EventAccumulator(str(events[0]), size_guidance={"scalars": 0})
            accumulator.Reload()
            if "Train/mean_reward" not in accumulator.Tags()["scalars"]:
                continue
            scalars = accumulator.Scalars("Train/mean_reward")
            if scalars[-1].step < 1400:  # skip smoke runs
                continue
            curves.append(
                np.interp(grid, [s.step for s in scalars], [s.value for s in scalars])
            )
        if not curves:
            continue
        # Individual seeds instead of a filled band: the seed-to-seed spread is
        # itself a result, and overlapping envelopes would hide it.
        for curve in curves:
            axis.plot(grid, curve, color=METHODS[name][1], lw=0.45, alpha=0.30)
        axis.plot(grid, np.mean(curves, axis=0), **style(name))
    axis.set_xlabel("PPO 迭代次数")
    axis.set_ylabel("平均回合回报")
    axis.grid(True)
    axis.set_xlim(0, 1500)
    axis.set_ylim(0, 650)
    axis.legend(loc="lower right", fontsize=6.2, ncol=1)
    finish(fig, "training")


FIGURE_FUNCTIONS = {
    "overview": figure_overview,
    "headline": figure_headline,
    "sim2sim": figure_sim2sim,
    "mechanism": figure_mechanism,
    "fixed": figure_fixed,
    "overload": figure_overload,
    "capacity": figure_capacity,
    "sensitivity": figure_sensitivity,
    "astar": figure_astar,
    "training": figure_training,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURE_FUNCTIONS), default=None)
    arguments = parser.parse_args()
    for name in arguments.only or FIGURE_FUNCTIONS:
        FIGURE_FUNCTIONS[name]()


if __name__ == "__main__":
    main()
