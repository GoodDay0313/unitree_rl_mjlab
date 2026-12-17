"""Learned correction of the simulated centre of pressure toward the real insoles.

The solver's centre of pressure under a rigid foot differs from what the FOOTRIX
insoles on the real G1 report, by about 16 mm on average on flat ground. A small
model trained on real-to-sim replays of rosbags predicts that difference from what
the simulation knows. :class:`CopCorrection` evaluates such a model on a batch in
torch. ``scripts/tools/fit_footrix_cop_correction.py`` fits one and writes the file
this module reads.

The model is gradient-boosted regression trees, one ensemble per foot and per
axis, stored as complete binary trees of a common depth. A leaf above the full
depth is padded with splits that always go left and copies of its value, so every
sample walks the same number of levels.

Inputs per foot, in this order:

1. ``x``, ``y``: the solver's centre of pressure in the sole frame, in mm.
2. ``fz``: the normal force over the robot's weight.
3. For each lag in ``lags``: the value of those three that many seconds earlier,
   minus the current value.

Output per foot: the real minus the simulated centre of pressure in mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

INPUTS_PER_STEP = 3
"""``x`` (mm), ``y`` (mm) and ``fz`` (over weight) per foot and time."""


@dataclass
class CopCorrection:
  """Tree ensembles for ``F`` feet and 2 axes, each of ``T`` trees of depth ``D``.

  Unused tree slots (an axis with fewer trees) predict zero.
  """

  feature: torch.Tensor
  """[F, 2, T, 2**D - 1] input index of each split."""
  threshold: torch.Tensor
  """[F, 2, T, 2**D - 1] a sample goes right when its input is above this."""
  leaf: torch.Tensor
  """[F, 2, T, 2**D] leaf values in mm, learning rate included."""
  baseline: torch.Tensor
  """[F, 2] constant added to the sum of the trees, in mm."""
  lags: tuple[float, ...]
  """History lags in seconds, in input order."""
  min_force: float
  """Smallest normal force, in newtons, of the samples the model was fitted on."""

  @classmethod
  def load(cls, path: str | Path, device: str = "cpu") -> CopCorrection:
    with np.load(path) as z:
      leaf = torch.tensor(z["leaf"], dtype=torch.float32, device=device)
      threshold = torch.tensor(z["threshold"], dtype=torch.float32, device=device)
      feature = torch.tensor(z["feature"], dtype=torch.long, device=device)
      correction = cls(
        feature=feature,
        threshold=threshold,
        leaf=leaf,
        baseline=torch.tensor(z["baseline"], dtype=torch.float32, device=device),
        lags=tuple(float(v) for v in z["lags"]),
        min_force=float(z["min_force"]),
      )
    internal, leaves = feature.shape[-1], leaf.shape[-1]
    if leaves != internal + 1 or leaves & (leaves - 1):
      raise ValueError(f"{path}: trees are not complete binary trees.")
    if int(feature.max()) >= correction.num_inputs:
      raise ValueError(f"{path}: a split reads an input the model does not have.")
    return correction

  @property
  def num_feet(self) -> int:
    return self.leaf.shape[0]

  @property
  def depth(self) -> int:
    return self.leaf.shape[-1].bit_length() - 1

  @property
  def num_inputs(self) -> int:
    return INPUTS_PER_STEP * (1 + len(self.lags))

  def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
    """``[..., F, num_inputs]`` inputs to ``[..., F, 2]`` corrections in mm."""
    lead = inputs.shape[:-2]
    F, _, T, internal = self.feature.shape
    x = inputs.reshape(-1, F, 1, 1, self.num_inputs).expand(-1, F, 2, T, -1)
    feature = self.feature.expand(x.shape[0], -1, -1, -1, -1)
    threshold = self.threshold.expand(x.shape[0], -1, -1, -1, -1)
    node = torch.zeros(x.shape[:-1], dtype=torch.long, device=inputs.device)
    for _ in range(self.depth):
      index = node.unsqueeze(-1)
      value = x.gather(-1, feature.gather(-1, index)).squeeze(-1)
      right = value > threshold.gather(-1, index).squeeze(-1)
      node = 2 * node + 1 + right.long()
    leaf = self.leaf.expand(x.shape[0], -1, -1, -1, -1)
    trees = leaf.gather(-1, (node - internal).unsqueeze(-1)).squeeze(-1)
    return (trees.sum(-1) + self.baseline).reshape(*lead, F, 2)


def lag_differences(history: torch.Tensor, steps: tuple[int, ...]) -> torch.Tensor:
  """Model inputs from a history ``[H, ..., F, 3]``, newest first.

  Returns ``[..., F, 3 * (1 + len(steps))]``: the current values, then for each lag
  the value ``steps[i]`` entries back minus the current one.
  """
  now = history[0]
  return torch.cat([now, *(history[k] - now for k in steps)], dim=-1)
