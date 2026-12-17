"""Fit the learned centre-of-pressure correction of the simulated FOOTRIX insoles.

Reads runs saved by ``scripts/demos/real_to_sim_replay.py`` (its ``--out`` npz) and
writes the file of :class:`mjlab.sensor.cop_correction.CopCorrection`, by default
``src/mjlab/sensor/footrix_cop_correction.npz``.

Per foot and axis, scikit-learn's ``HistGradientBoostingRegressor`` predicts the
real minus the simulated centre of pressure in mm. Its inputs are what the sensor
has during RL training: the solver's centre of pressure, the normal force over the
weight, and their change over each lag (see ``mjlab.sensor.cop_correction``). The
insoles' centre of pressure is first shifted back by their 40 ms delay. Rows are
samples where the insole and the simulation both load the foot above 50 N and the
replay's pelvis assist is under 10% of the weight. Each npz is its own clip: lags
do not reach across files.

The lags default to 20, 60 and 100 ms, one, three and five 50 Hz policy steps of the
G1 velocity tasks. The sensor takes its history once per environment step, so the
lags must be whole multiples of the task's step.

  uv run --with scikit-learn python scripts/tools/fit_footrix_cop_correction.py \\
    logs/footrix_rough/flat_final.npz logs/footrix_rough/gravel_seed{0,1,2,3}.npz
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

# Not a dependency of mjlab: run with ``uv run --with scikit-learn``.
from sklearn.ensemble import (  # pyright: ignore[reportMissingImports]
  HistGradientBoostingRegressor,
)

from mjlab.sensor.cop_correction import CopCorrection

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FitConfig:
  replays: tyro.conf.Positional[tuple[Path, ...]]
  """Saved real-to-sim replays (npz), one clip each."""
  out: Path = REPO / "src/mjlab/sensor/footrix_cop_correction.npz"
  lags: tuple[float, ...] = (0.02, 0.06, 0.1)
  """History lags in seconds."""
  insole_delay: float = 0.04
  """How far the insoles lag the simulated contact forces, in seconds."""
  min_force: float = 50.0
  """Both the insole and the simulation must load a foot above this, in newtons."""
  max_assist: float = 0.1
  """Largest pelvis assist force, as a share of the weight, of a training row."""
  iterations: int = 200
  """Trees per foot and axis."""


@dataclass
class Clip:
  inputs: np.ndarray  # [2, T, 3 * (1 + L)]
  target: np.ndarray  # [2, T, 2] real - sim CoP, mm
  rows: np.ndarray  # [2, T]


def load_clip(path: Path, cfg: FitConfig) -> Clip:
  z = np.load(path)
  t = z["t"]
  dt = float(np.median(np.diff(t)))
  weight = float(z["weight"])

  def samples(seconds: float) -> int:
    n = round(seconds / dt)
    if n < 1 or abs(n * dt - seconds) > 1e-6:
      raise ValueError(f"{path}: {seconds} s is not a whole number of {dt} s rows.")
    return n

  # The sensor's inputs: the solver CoP (zero for an unloaded foot) and the force
  # along the sole normal.
  cop = np.nan_to_num(z["sim_cop"].transpose(1, 0, 2) * 1e3, nan=0.0)
  normal = np.abs(z["sim_grf_foot"][..., 2]).T
  now = np.concatenate([cop, (normal / weight)[..., None]], -1)  # [2, T, 3]
  parts = [now]
  for lag in cfg.lags:
    n = samples(lag)
    past = np.concatenate([np.repeat(now[:, :1], n, 1), now[:, :-n]], 1)
    parts.append(past - now)

  d = samples(cfg.insole_delay)

  def shift(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x[d:], np.repeat(x[-1:], d, 0)])

  real_cop = shift(z["real_cop"]).transpose(1, 0, 2) * 1e3
  real_fz = shift(z["real_fz"]).T
  target = real_cop - cop
  assist = np.linalg.norm(z["assist"][:, :3], axis=1) < cfg.max_assist * weight
  rows = (
    (real_fz > cfg.min_force)
    & (normal > cfg.min_force)
    & assist
    & np.isfinite(target).all(-1)
  )
  return Clip(np.concatenate(parts, -1), target, rows)


def fit(x: np.ndarray, y: np.ndarray, iterations: int) -> HistGradientBoostingRegressor:
  return HistGradientBoostingRegressor(
    max_iter=iterations,
    learning_rate=0.05,
    max_depth=3,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
  ).fit(x, y)


def complete_tree(
  nodes: np.ndarray, depth: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """``(feature [I], threshold [I], leaf [I + 1])`` of one scikit-learn tree.

  Heap order: node ``i`` has children ``2i + 1`` (input at or below the
  threshold) and ``2i + 2``. A leaf above ``depth`` becomes splits that always go
  left, with its value in every leaf below.
  """
  internal = 2**depth - 1
  feature = np.zeros(internal, np.int64)
  threshold = np.full(internal, np.inf)
  leaf = np.zeros(internal + 1)
  stack = [(0, 0, 0)]  # (node, slot, level)
  while stack:
    node, slot, level = stack.pop()
    row = nodes[node]
    if level == depth:
      if not row["is_leaf"]:
        raise ValueError(f"a tree is deeper than {depth}")
      leaf[slot - internal] = row["value"]
    elif row["is_leaf"]:
      stack += [(node, 2 * slot + 1, level + 1), (node, 2 * slot + 2, level + 1)]
    else:
      feature[slot] = row["feature_idx"]
      threshold[slot] = row["num_threshold"]
      stack += [
        (int(row["left"]), 2 * slot + 1, level + 1),
        (int(row["right"]), 2 * slot + 2, level + 1),
      ]
  return feature, threshold, leaf


def complete_trees(
  model: HistGradientBoostingRegressor, depth: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """``(feature [T, I], threshold [T, I], leaf [T, I + 1])`` of one ensemble."""
  trees = [complete_tree(p[0].nodes, depth) for p in model._predictors]  # type: ignore[attr-defined]
  return tuple(np.stack(parts) for parts in zip(*trees, strict=True))  # type: ignore[return-value]


def main(cfg: FitConfig) -> None:
  clips = [load_clip(p, cfg) for p in cfg.replays]
  depth = 3
  arrays: dict[str, list] = {"feature": [], "threshold": [], "leaf": [], "baseline": []}
  models = []
  for foot in range(2):
    x = np.concatenate([c.inputs[foot][c.rows[foot]] for c in clips])
    y = np.concatenate([c.target[foot][c.rows[foot]] for c in clips])
    print(
      f"foot {foot}: {len(x)} rows, mean |real - sim| "
      f"{np.linalg.norm(y, axis=1).mean():.1f} mm"
    )
    axes = [fit(x, y[:, a], cfg.iterations) for a in range(2)]
    models.append(axes)
    per_axis = [complete_trees(m, depth) for m in axes]
    for i, key in enumerate(("feature", "threshold", "leaf")):
      arrays[key].append(np.stack([p[i] for p in per_axis]))
    arrays["baseline"].append(
      [float(m._baseline_prediction.ravel()[0]) for m in axes]  # type: ignore[attr-defined]
    )
  cfg.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    cfg.out,
    feature=np.stack(arrays["feature"]).astype(np.int16),
    threshold=np.stack(arrays["threshold"]).astype(np.float32),
    leaf=np.stack(arrays["leaf"]).astype(np.float32),
    baseline=np.array(arrays["baseline"], np.float32),
    lags=np.array(cfg.lags),
    min_force=np.array(cfg.min_force),
    replays=np.array([p.name for p in cfg.replays]),
  )

  # The torch evaluation must give scikit-learn's predictions.
  correction = CopCorrection.load(cfg.out)
  worst = 0.0
  for c in clips:
    sk = np.stack(
      [
        np.concatenate([models[f][a].predict(c.inputs[f][c.rows[f]]) for f in range(2)])
        for a in range(2)
      ],
      1,
    )
    both = torch.tensor(np.stack([c.inputs[0], c.inputs[1]], 1), dtype=torch.float32)
    ours = correction(both).numpy()  # [T, 2, 2]
    ours = np.concatenate([ours[c.rows[f], f] for f in range(2)])
    worst = max(worst, float(np.abs(ours - sk).max()))
  print(f"wrote {cfg.out}; torch vs scikit-learn max difference {worst:.2e} mm")
  if worst > 1e-2:
    raise RuntimeError("the exported trees do not reproduce scikit-learn")


if __name__ == "__main__":
  main(tyro.cli(FitConfig))
