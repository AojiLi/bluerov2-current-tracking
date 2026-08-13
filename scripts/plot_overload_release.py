#!/usr/bin/env python3
"""Plot mechanism traces from current-reduction evaluation JSON files."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("inputs", nargs="+", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()


def label_for(result: dict) -> str:
    if result["controller"] == "pi":
        return "PI (conditional integration)" if result.get("pi_anti_windup") else "PI"
    return "Conditional integration" if result["variant"].endswith("_aw") else "Ordinary integration"


results = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
if any(result["scenario"] != "overload_release" for result in results):
    parser.error("all inputs must use the overload_release scenario")
if any("time_series" not in result for result in results):
    parser.error("rerun inputs with --record-time-series")

fig, axes = plt.subplots(5, 1, figsize=(8.0, 10.0), sharex=True)
metrics = (
    ("current_speed_m_s", "Current (m/s)"),
    ("position_error_m", "Position error (m)"),
    ("integral_norm", "Integral norm"),
    ("integral_gate_block_rate", "Paused integral axes (fraction)"),
    ("motor_saturation_rate", "Motor saturation (fraction)"),
)
groups = defaultdict(list)
for result in results:
    groups[label_for(result)].append(result["time_series"])
for label, traces in groups.items():
    time = np.asarray(traces[0]["time_s"])
    for axis, (metric, ylabel) in zip(axes, metrics):
        values = np.asarray([trace[metric] for trace in traces])
        mean = values.mean(axis=0)
        axis.plot(time, mean, label=label, linewidth=1.6)
        if len(traces) > 1:
            std = values.std(axis=0, ddof=1)
            axis.fill_between(time, mean - std, mean + std, alpha=0.14)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
for axis in axes:
    axis.axvline(6.0, color="black", linestyle="--", linewidth=1.0)
axes[3].set_ylim(bottom=0.0)
axes[4].set_ylim(bottom=0.0)
axes[0].legend(ncol=2, frameon=False)
axes[-1].set_xlabel("Time (s)")
fig.tight_layout()
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=200)
print(args.output.resolve())
