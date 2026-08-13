from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "low_level_tracker" / "anti_windup.py"


def _load_anti_windup_module():
    spec = importlib.util.spec_from_file_location("strong_current_anti_windup", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


anti_windup = _load_anti_windup_module()


MIXER = torch.tensor(
    [
        [-1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, -1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 1.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, -1.0, -1.0, 0.0],
    ]
)
ACTION_SIGNS = torch.tensor([-1.0, -1.0, 1.0, -1.0, -1.0, -1.0])


def test_unsaturated_action_allows_normal_integration() -> None:
    error = torch.tensor([[1.0, -2.0, 0.5, -0.25, 0.75, -1.0]])
    integral = torch.tensor([[0.4, -0.3, 0.2, -0.1, 0.6, -0.5]])
    actions = torch.tensor([[-0.20, 0.15, 0.10, 0.05, -0.10, 0.15]])

    gate = anti_windup.anti_windup_gate(
        error, integral, actions, MIXER, ACTION_SIGNS
    )

    assert gate.dtype == torch.bool
    assert gate.shape == error.shape
    assert torch.all(gate)


def test_saturation_freezes_only_error_requesting_more_action() -> None:
    # Positive Fx/Fy errors require negative simulator actions. Their combined
    # raw motor demand reaches +/-2, so both axes are pushing farther into the
    # same saturation direction. All unrelated axes retain integration.
    error = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    integral = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    actions = torch.tensor([[-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]])

    gate = anti_windup.anti_windup_gate(
        error, integral, actions, MIXER, ACTION_SIGNS
    )

    assert gate.tolist() == [[False, False, True, True, True, True]]


def test_reversed_error_releases_a_saturated_integral() -> None:
    # The position errors now oppose the accumulated integral. Even when the
    # current action is saturated in the error-requested direction, conditional
    # integration must permit unwinding rather than keep the state frozen.
    error = torch.tensor([[-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]])
    integral = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    actions = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])

    gate = anti_windup.anti_windup_gate(
        error, integral, actions, MIXER, ACTION_SIGNS
    )

    assert torch.all(gate)
