"""Adapter from canonical body wrench to the retained Isaac Lab convention."""

from __future__ import annotations

import torch


class IsaacLabActionAdapter:
    """Apply the legacy action signs shared by every compared controller.

    The retained simulator's ArduSub mixer/thruster-axis convention reverses
    horizontal force and all torque axes. Keeping this in one adapter prevents
    controller implementations from embedding simulator-specific signs.
    """

    def __init__(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.signs = torch.tensor(
            (-1.0, -1.0, 1.0, -1.0, -1.0, -1.0),
            device=device,
            dtype=dtype,
        )

    def __call__(self, canonical_wrench: torch.Tensor) -> torch.Tensor:
        if canonical_wrench.ndim != 2 or canonical_wrench.shape[1] != 6:
            raise ValueError("canonical_wrench must have shape [N, 6]")
        return canonical_wrench * self.signs
