"""Tactile foot sensor: per-taxel sole forces from each foot's contacts.

The simulator does not resolve a pressure field under a rigid foot. It gives a
resultant per foot, a net force and the point it acts through, and the individual
contacts behind it. This sensor spreads that load over a set of taxels on the sole:

1. Read the foot's net contact force and its centre of pressure from a native
   MuJoCo contact sensor (``reduce="netforce"``).
2. Cast one ray per taxel along the sole normal. Each ray returns the gap to the
   surface under that taxel and the surface normal there.
3. Weight each taxel by how well the sole faces the surface times an exponential
   decay in its gap, and normalize so the taxel forces sum to the net normal force.
4. Blend each taxel with the mean of its nearest neighbours to mimic sole
   compliance.
5. With ``model="resultant_wrench"`` or ``"per_contact"``, tilt the distribution so
   its centre of pressure equals the foot's own.

With ``cop_correction``, step 5 tilts to the solver's centre of pressure plus a
learned offset toward what the real insoles report (:mod:`mjlab.sensor.cop_correction`).

With ``model="per_contact"``, step 3 also places the load around the solver's
individual contacts where the rays see uneven ground. On flat ground it is the same
as ``"resultant_wrench"``.

Steps 1 to 4 follow TactileStep (arXiv 2609.28959). The paper does not state its
decay, neighbour count or blend factor, so the defaults here are ours. Step 5 is an
addition: on a rigid flat sole every gap is equal, so the gap weights say which
taxels can carry load but nothing about where the load sits.

This is a force-conserving sensor model, not a resolved pressure simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.entity import Entity
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.sensor.contact_sensor import (
  ContactMatch,
  ContactSensor,
  ContactSensorCfg,
)
from mjlab.sensor.cop_correction import CopCorrection, lag_differences
from mjlab.sensor.raycast_sensor import (
  GridPatternCfg,
  PatternCfg,
  RayCastData,
  RayCastSensor,
  RayCastSensorCfg,
)
from mjlab.utils.lab_api.math import matrix_from_quat

TactileModel = Literal["resultant_wrench", "resultant_raycast", "per_contact"]


def distribute_resultant_force(
  normal_force: torch.Tensor,
  gaps: torch.Tensor,
  alignment: torch.Tensor,
  neighbors: torch.Tensor,
  gap_decay: float = 0.002,
  normal_power: float = 1.0,
  diffusion: float = 0.3,
) -> torch.Tensor:
  """Share one resultant normal force over the taxels of each foot.

  Gaps are taken relative to the smallest gap of the foot, which is identical after
  normalization and never yields all-zero weights. After the neighbour blend the
  forces are rescaled so they still sum to the resultant. Taxels whose ray hit
  nothing (``gap = inf``) carry no force. A loaded foot none of whose rays hit
  anything gets a uniform distribution so the resultant is still conserved.

  Args:
    normal_force: ``[..., ]`` net normal force per foot (negative values read as 0).
    gaps: ``[..., N]`` ray-cast gap per taxel in metres, ``inf`` for no hit.
    alignment: ``[..., N]`` facing term in ``[0, 1]`` per taxel.
    neighbors: ``[N, K]`` indices of each taxel's nearest neighbours (``K`` may be 0).
    gap_decay: Decay length of the gap weight in metres.
    normal_power: Exponent on the facing term.
    diffusion: Blend factor with the neighbour mean, in ``[0, 1]``.

  Returns:
    ``[..., N]`` taxel forces summing to ``normal_force``.
  """
  force = normal_force.clamp(min=0.0).unsqueeze(-1)
  seen = torch.isfinite(gaps)
  safe_gaps = torch.where(seen, gaps, torch.zeros_like(gaps))
  smallest = torch.where(seen, gaps, torch.full_like(gaps, torch.inf))
  smallest = smallest.min(dim=-1, keepdim=True).values
  smallest = torch.where(torch.isfinite(smallest), smallest, torch.zeros_like(smallest))
  decay = torch.exp(-(safe_gaps - smallest) / gap_decay) * seen
  weights = alignment.clamp(0.0, 1.0) ** normal_power * decay
  # Every facing term vanished: fall back to the gap term alone.
  weights = torch.where(weights.sum(dim=-1, keepdim=True) > 0.0, weights, decay)
  # No ray saw a surface: spread evenly so the resultant is conserved.
  weights = torch.where(
    weights.sum(dim=-1, keepdim=True) > 0.0, weights, torch.ones_like(weights)
  )
  taxels = force * weights / weights.sum(dim=-1, keepdim=True)
  if diffusion == 0.0 or neighbors.shape[-1] == 0:
    return taxels
  return _diffuse(taxels, neighbors, diffusion, force)


def _diffuse(
  taxels: torch.Tensor,
  neighbors: torch.Tensor,
  diffusion: float | torch.Tensor,
  force: torch.Tensor,
  surface: torch.Tensor | None = None,
  edge_height: float = 0.0,
) -> torch.Tensor:
  """Blend each taxel with its neighbours' mean and restore the force total.

  With ``surface`` (``[..., N]`` heights, non-finite for no hit), a neighbour more
  than ``edge_height`` above or below a taxel, or without a hit, does not take
  part. Load then stays on its own side of a step and off taxels over nothing.
  """
  nearby = taxels[..., neighbors]
  if surface is not None:
    delta = (surface.unsqueeze(-1) - surface[..., neighbors]).abs()
    # NaN (both rays missed) and inf compare false and keep the centre value.
    nearby = torch.where(delta <= edge_height, nearby, taxels.unsqueeze(-1))
  blended = (1.0 - diffusion) * taxels + diffusion * nearby.mean(-1)
  total = blended.sum(dim=-1, keepdim=True)
  return torch.where(total > 0.0, blended * force / total.clamp_min(1e-12), taxels)


def _plane_residual(gaps: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
  """``[..., N]`` gaps minus their least-squares plane over the finite hits.

  Taxels without a hit stay ``inf``. The 2x2 normal equations are solved in closed
  form so a batch needs no host synchronization.
  """
  valid = gaps.isfinite()
  count = valid.sum(-1, keepdim=True).clamp_min(1)
  height = torch.where(valid, gaps, 0.0)
  height = (height - height.sum(-1, keepdim=True) / count) * valid
  centre = (valid.to(positions.dtype) @ positions) / count
  xy = (positions - centre.unsqueeze(-2)) * valid.unsqueeze(-1)
  x, y = xy.unbind(-1)
  xx = x.square().sum(-1) + 1e-10
  yy = y.square().sum(-1) + 1e-10
  cross = (x * y).sum(-1)
  xh, yh = (x * height).sum(-1), (y * height).sum(-1)
  det = (xx * yy - cross.square()).clamp_min(1e-20)
  sx = (yy * xh - cross * yh) / det
  sy = (xx * yh - cross * xh) / det
  residual = height - sx.unsqueeze(-1) * x - sy.unsqueeze(-1) * y
  return torch.where(valid, residual, torch.inf)


def terrain_relief(gaps: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
  """``[...]`` RMS of the ray gaps about their best plane, in metres.

  A sole tilted over flat ground, or flat over a smooth slope, has zero relief.
  Taxels without a hit are left out, and a foot with no hit has zero relief.
  """
  return _finite_rms(_plane_residual(gaps, positions))


def _finite_rms(values: torch.Tensor) -> torch.Tensor:
  valid = values.isfinite()
  square = torch.where(valid, values.square(), 0.0)
  return (square.sum(-1) / valid.sum(-1).clamp_min(1)).sqrt()


def distribute_contact_forces(
  normal_force: torch.Tensor,
  gaps: torch.Tensor,
  alignment: torch.Tensor,
  positions: torch.Tensor,
  neighbors: torch.Tensor,
  contact_xy: torch.Tensor,
  contact_load: torch.Tensor,
  profile: torch.Tensor | None,
  cfg: TactileFootSensorCfg,
  contact_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
  """Share the net normal force around the solver's individual contacts.

  The ray prior of :func:`distribute_resultant_force` (gap plus ``profile``,
  facing term, no blend) is multiplied, per contact, by a Gaussian of width
  ``cfg.contact_sigma`` around that contact and normalized over the taxels. The
  kernels are summed with the contacts' shares of their total load and scaled to
  ``normal_force``. Contact loads only set shares, so the net force is kept even
  when the slots hold fewer contacts than the solver made.

  How much of this localized map replaces the prior grows from 0 to 1 across
  ``cfg.relief_range`` of :func:`terrain_relief`. Flat ground and smooth slopes
  therefore give exactly the resultant model. The neighbour blend goes from
  ``cfg.diffusion`` to ``cfg.rough_diffusion`` over the same range and does not
  cross a height change of more than three ``cfg.gap_decay``.

  Args:
    normal_force: ``[...]`` net normal force per foot in newtons.
    gaps: ``[..., N]`` ray-cast gaps in metres, ``inf`` for no hit, without the
      sole profile.
    alignment: ``[..., N]`` facing term per taxel.
    positions: ``[N, 2]`` taxel positions in the sole plane in metres.
    neighbors: ``[N, K]`` nearest-neighbour indices.
    contact_xy: ``[..., C, 2]`` contact points in the sole plane in metres.
    contact_load: ``[..., C]`` contact force along the sole normal. Slots that are
      empty, zero or non-finite are ignored.
    profile: ``[N]`` sole profile in metres, or ``None``.
    cfg: Sensor configuration with the contact parameters.
    contact_offsets: ``[N]`` height changes in metres added to the profile inside
      the contact kernels only. Negative values let contacts load raised taxels.

  Returns:
    ``[..., N]`` nonnegative taxel forces summing to ``normal_force``.
  """
  effective = gaps if profile is None else gaps + profile
  prior = distribute_resultant_force(
    normal_force, effective, alignment, neighbors, cfg.gap_decay, cfg.normal_power, 0.0
  )
  residual = _plane_residual(gaps, positions)
  relief = _finite_rms(residual)
  low, high = cfg.relief_range
  fraction = ((relief - low) / (high - low)).clamp(0.0, 1.0).unsqueeze(-1)

  active = (contact_load > 0) & contact_load.isfinite() & contact_xy.isfinite().all(-1)
  loads = torch.where(active, contact_load, 0.0)
  points = torch.where(active.unsqueeze(-1), contact_xy, 0.0)
  # -|p - c|^2 / 2 up to a per-contact constant, which the softmax drops. This
  # avoids a [..., C, N, 2] temporary.
  spatial = points @ positions.T - 0.5 * positions.square().sum(-1)
  log_prior = prior.clamp_min(1e-30).log().masked_fill(prior <= 0, -1e9)
  if contact_offsets is not None:
    log_prior = log_prior - contact_offsets / cfg.gap_decay
  kernels = torch.softmax(
    spatial / cfg.contact_sigma**2 + cfg.contact_prior_power * log_prior.unsqueeze(-2),
    dim=-1,
  )
  total = loads.sum(-1, keepdim=True)
  shares = loads / total.clamp_min(1e-12)
  localized = (shares.unsqueeze(-2) @ kernels).squeeze(-2) * normal_force.clamp(
    min=0.0
  ).unsqueeze(-1)
  fraction = fraction * (total > 0)
  taxels = torch.lerp(prior, localized, fraction)
  if neighbors.shape[-1] == 0:
    return taxels
  blend: float | torch.Tensor = cfg.diffusion
  if cfg.rough_diffusion is not None:
    blend = cfg.diffusion + fraction * (cfg.rough_diffusion - cfg.diffusion)
  return _diffuse(
    taxels,
    neighbors,
    blend,
    normal_force.clamp(min=0.0).unsqueeze(-1),
    residual,
    3.0 * cfg.gap_decay,
  )


def match_center_of_pressure(
  taxels: torch.Tensor,
  positions: torch.Tensor,
  target: torch.Tensor,
  tilt_limit: float = 400.0,
  iterations: int = 4,
) -> torch.Tensor:
  """Tilt taxel distributions so their centre of pressure equals a target.

  Each taxel is scaled by ``exp(tilt . xy)`` and the result is rescaled to the same
  total. Among distributions with the target centre this is the one closest, in
  relative entropy, to the input. Forces stay nonnegative and unloaded taxels stay at
  zero. The two tilt numbers come from a fixed number of Newton steps with a
  closed-form 2x2 solve, so the function is branch-free and batches over any leading
  dimensions. A target outside the loaded taxels cannot be met; the tilt is capped
  and the result leans as far as the cap allows.

  Args:
    taxels: ``[..., N]`` nonnegative taxel forces.
    positions: ``[N, 2]`` taxel positions in the sole plane, in metres.
    target: ``[..., 2]`` target centre of pressure in the same coordinates.
      Non-finite targets leave the distribution unchanged.
    tilt_limit: Cap on the tilt magnitude in 1/m.
    iterations: Number of Newton steps.

  Returns:
    ``[..., N]`` taxel forces with the same per-foot total.
  """
  total = taxels.sum(dim=-1, keepdim=True)
  active = taxels > 0.0
  count = active.sum(dim=-1, keepdim=True)
  valid = (
    (total > 0.0) & (count >= 3) & torch.isfinite(target).all(dim=-1, keepdim=True)
  )

  share = taxels / total.clamp_min(1e-30)
  base = torch.where(active, share.clamp_min(1e-30).log(), torch.full_like(share, -1e9))
  center = (positions * active.unsqueeze(-1)).sum(dim=-2) / count.clamp_min(1)
  xy = positions - center.unsqueeze(-2)  # [..., N, 2]
  goal = torch.where(valid, target - center, torch.zeros_like(center))

  tilt = torch.zeros_like(goal)
  for _ in range(iterations):
    weight = torch.softmax(base + (xy * tilt.unsqueeze(-2)).sum(dim=-1), dim=-1)
    mean = (weight.unsqueeze(-1) * xy).sum(dim=-2)
    error = goal - mean
    centered = xy - mean.unsqueeze(-2)
    cxx = (weight * centered[..., 0] ** 2).sum(dim=-1) + 1e-10
    cyy = (weight * centered[..., 1] ** 2).sum(dim=-1) + 1e-10
    cxy = (weight * centered[..., 0] * centered[..., 1]).sum(dim=-1)
    det = (cxx * cyy - cxy * cxy).clamp_min(1e-20)
    step_x = (cyy * error[..., 0] - cxy * error[..., 1]) / det
    step_y = (cxx * error[..., 1] - cxy * error[..., 0]) / det
    tilt = tilt + torch.stack([step_x, step_y], dim=-1)
    norm = tilt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    tilt = tilt * (tilt_limit / norm).clamp(max=1.0)

  weight = torch.softmax(base + (xy * tilt.unsqueeze(-2)).sum(dim=-1), dim=-1)
  return torch.where(valid, total * weight, taxels)


def nearest_neighbors(positions: torch.Tensor, count: int) -> torch.Tensor:
  """Indices ``[N, count]`` of each taxel's nearest neighbours in the sole plane."""
  count = min(count, positions.shape[0] - 1)
  if count <= 0:
    return torch.zeros(
      (positions.shape[0], 0), dtype=torch.long, device=positions.device
    )
  distance = torch.cdist(positions, positions)
  distance.fill_diagonal_(torch.inf)
  return distance.argsort(dim=-1)[:, :count]


@dataclass
class TaxelPatternCfg(GridPatternCfg):
  """Taxels on the sole: a rectangular grid, or explicit points.

  Taxels lie in the frame's local XY plane and rays leave along local ``-Z``. Ray
  origins start ``inset`` inside the foot so a taxel that touches, or sinks slightly
  into, the surface still hits it.
  """

  size: tuple[float, float] = (0.18, 0.06)
  """Sole rectangle (length, width) in metres covered by the grid."""

  resolution: float | tuple[float, float] = 0.02
  """Taxel spacing in metres, either shared or per axis as ``(x, y)``."""

  points: tuple[tuple[float, float], ...] | None = None
  """Explicit taxel XY positions in the frame, in metres. Overrides the grid."""

  inset: float = 0.03
  """How far inside the foot each ray starts, in metres."""

  def taxel_positions(self, device: str) -> torch.Tensor:
    """Taxel positions ``[N, 2]`` in the frame's XY plane."""
    if self.points is not None:
      return torch.tensor(self.points, device=device, dtype=torch.float32)
    offsets, _ = GridPatternCfg.generate_rays(self, None, device)
    return offsets[:, :2].clone()

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    del mj_model  # Unused.
    if self.direction != (0.0, 0.0, -1.0):
      raise ValueError("TaxelPatternCfg rays leave along the frame's local -Z.")
    positions = self.taxel_positions(device)
    offsets = torch.zeros((positions.shape[0], 3), device=device)
    offsets[:, :2] = positions
    offsets[:, 2] = self.inset
    directions = torch.tensor([0.0, 0.0, -1.0], device=device).expand_as(offsets)
    return offsets, directions.clone()


@dataclass
class TactileFootData(RayCastData):
  """Raycast data extended with per-taxel forces.

  ``F`` is the number of feet (frames) and ``N`` the number of taxels per foot.
  Positions are in each foot frame's XY plane.
  """

  taxel_force: torch.Tensor
  """[B, F, N] normal force per taxel in newtons. Sums to ``normal_force``."""

  taxel_gap: torch.Tensor
  """[B, F, N] ray-cast gap under each taxel in metres. ``inf`` if nothing is hit."""

  normal_force: torch.Tensor
  """[B, F] net contact force along the sole normal in newtons."""

  cop_b: torch.Tensor
  """[B, F, 2] centre of pressure of the taxel forces. Zero when unloaded."""

  contact_cop_b: torch.Tensor
  """[B, F, 2] centre of pressure reported by the contact solver. Zero when
  unloaded."""

  cop_correction_b: torch.Tensor
  """[B, F, 2] learned offset added to ``contact_cop_b`` before the taxels are
  tilted to it, in metres. Zero without ``cop_correction``."""

  contact_area: torch.Tensor
  """[B, F] fraction of taxels above ``contact_threshold``."""

  taxel_pos_b: torch.Tensor
  """[N, 2] taxel positions in the foot frame."""


@dataclass
class TactileFootSensorCfg(RayCastSensorCfg):
  """Per-taxel sole forces for one or more feet.

  ``frame`` lists one site, body or geom per foot whose XY plane is the sole plane
  and whose ``-Z`` points out of the sole. ``contact_bodies`` names, in the same
  order, the body whose contacts make up that foot's resultant.
  """

  pattern: PatternCfg = field(default_factory=TaxelPatternCfg)
  """Taxel layout. Must be a :class:`TaxelPatternCfg`."""

  max_distance: float = 0.08
  """Ray length including the pattern's inset. Surfaces farther than this below a
  taxel count as no hit."""

  contact_bodies: tuple[str, ...] = ()
  """One body name per frame, in frame order, within that frame's entity."""

  contact_mode: Literal["body", "subtree"] = "subtree"
  """Whether a foot's resultant covers the named body only or its whole subtree."""

  contact_secondary: ContactMatch | None = None
  """What the feet may touch (e.g. the terrain body). ``None`` means anything."""

  model: TactileModel = "resultant_wrench"
  """``"resultant_raycast"`` is the TactileStep distribution of the force alone.
  ``"resultant_wrench"`` also matches the foot's centre of pressure.
  ``"per_contact"`` also places the load around the solver's individual contacts
  where the rays see uneven ground (see :func:`distribute_contact_forces`), then
  matches the centre of pressure."""

  contact_slots: int = 16
  """``per_contact``: strongest contacts read per foot. The net force is kept even
  when a foot has more contacts."""

  contact_sigma: float = 0.016
  """``per_contact``: standard deviation of the Gaussian around each contact, in
  metres."""

  contact_prior_power: float = 1.0
  """``per_contact``: exponent on the ray prior inside each contact kernel. Below 1
  the contact location counts for more than the gaps and the sole profile."""

  contact_height_offsets: tuple[float, ...] | None = None
  """``per_contact``: one height change per taxel, in metres, added to
  ``sole_profile`` inside the contact kernels only, so flat ground is unaffected.
  Negative values let contacts load parts of the sole that a flat floor does not
  reach."""

  relief_range: tuple[float, float] = (0.0005, 0.0025)
  """``per_contact``: RMS ray-gap relief about the best plane, in metres, over which
  the model moves from the resultant distribution to the contact one."""

  rough_diffusion: float | None = None
  """``per_contact``: neighbour blend at the top of ``relief_range``, reached
  linearly from ``diffusion``. ``None`` keeps ``diffusion`` everywhere."""

  gap_decay: float = 0.002
  """Decay length of the gap weight in metres."""

  sole_profile: tuple[float, ...] | None = None
  """Effective height of each taxel above the sole plane in metres, in pattern
  order. It is added to the taxel's ray-cast gap, so taxels that a real sole loads
  less on flat ground (raised, softer or less sensitive ones) carry less of the
  load. ``None`` is a uniform sole. ``mjlab.sensor.footrix_calibration.SOLE_PROFILE``
  is the one fitted to the FOOTRIX insoles on the G1 for the default
  ``gap_decay``."""

  normal_power: float = 1.0
  """Exponent on the facing term between the sole normal and the surface normal."""

  num_neighbors: int = 4
  """Number of nearest taxels in the compliance blend."""

  diffusion: float = 0.3
  """Blend factor with the neighbour mean, in ``[0, 1]``. Zero disables it."""

  tilt_limit: float = 400.0
  """Cap on the centre-of-pressure tilt in 1/m."""

  newton_iterations: int = 4
  """Newton steps of the centre-of-pressure match."""

  contact_threshold: float = 0.5
  """Taxel force in newtons above which a taxel counts toward ``contact_area``."""

  cop_correction: str | None = None
  """File of a learned correction of the solver's centre of pressure toward the
  real insoles (:mod:`mjlab.sensor.cop_correction`). The taxels are then tilted to
  the corrected point. ``mjlab.sensor.footrix_calibration.COP_CORRECTION`` is the
  one for the FOOTRIX insoles on the G1, with left and right as the two frames.
  Its history is sampled at each ``sim.sense()``, once per environment step, so
  the file's lags must be whole environment steps. Not used by
  ``"resultant_raycast"``, which does not match the centre of pressure."""

  cop_correction_fade: float = 0.5
  """Below the correction's fitted ``min_force`` it fades out linearly, reaching
  zero at this fraction of it."""

  def __post_init__(self) -> None:
    if not isinstance(self.pattern, TaxelPatternCfg):
      raise ValueError(f"Sensor '{self.name}': pattern must be a TaxelPatternCfg.")
    if self.model not in ("resultant_wrench", "resultant_raycast", "per_contact"):
      raise ValueError(f"Sensor '{self.name}': unknown model {self.model!r}.")
    if (
      self.contact_slots < 1
      or not math.isfinite(self.contact_sigma)
      or self.contact_sigma <= 0
    ):
      raise ValueError(
        f"Sensor '{self.name}': contact_slots and contact_sigma must be positive."
      )
    if not math.isfinite(self.contact_prior_power) or self.contact_prior_power <= 0:
      raise ValueError(
        f"Sensor '{self.name}': contact_prior_power must be finite and positive."
      )
    if self.contact_height_offsets is not None and not all(
      math.isfinite(h) for h in self.contact_height_offsets
    ):
      raise ValueError(f"Sensor '{self.name}': contact_height_offsets must be finite.")
    low, high = self.relief_range
    if not (math.isfinite(high) and 0.0 <= low < high):
      raise ValueError(
        f"Sensor '{self.name}': relief_range must satisfy 0 <= low < high."
      )
    if self.rough_diffusion is not None and not 0.0 <= self.rough_diffusion <= 1.0:
      raise ValueError(f"Sensor '{self.name}': rough_diffusion must be in [0, 1].")
    if self.gap_decay <= 0.0 or not 0.0 <= self.diffusion <= 1.0:
      raise ValueError(
        f"Sensor '{self.name}': gap_decay must be positive and diffusion in [0, 1]."
      )
    if self.ray_alignment != "base":
      raise ValueError(f"Sensor '{self.name}': taxel rays must rotate with the foot.")
    if self.cop_correction is not None and self.model == "resultant_raycast":
      raise ValueError(
        f"Sensor '{self.name}': cop_correction needs a model that matches the "
        "centre of pressure."
      )
    if not 0.0 <= self.cop_correction_fade < 1.0:
      raise ValueError(f"Sensor '{self.name}': cop_correction_fade must be in [0, 1).")
    if self.sole_profile is not None:
      if not all(math.isfinite(h) and h >= 0.0 for h in self.sole_profile):
        raise ValueError(
          f"Sensor '{self.name}': sole_profile must be finite and nonnegative."
        )

  def build(self) -> TactileFootSensor:
    return TactileFootSensor(self)


class TactileFootSensor(RayCastSensor):
  """Per-taxel sole forces from each foot's contacts.

  Inherits all raycasting from :class:`RayCastSensor` and owns one native contact
  sensor per foot for the resultant, plus one for the strongest contacts with
  ``model="per_contact"``. Access taxel forces via ``sensor.data.taxel_force``
  (shape ``[B, F, N]``).
  """

  cfg: TactileFootSensorCfg

  def __init__(self, cfg: TactileFootSensorCfg) -> None:
    super().__init__(cfg)
    frames = cfg.frame if isinstance(cfg.frame, tuple) else (cfg.frame,)
    if len(cfg.contact_bodies) != len(frames):
      raise ValueError(
        f"Sensor '{cfg.name}': contact_bodies needs one body per frame "
        f"({len(frames)}), got {len(cfg.contact_bodies)}."
      )
    self._contact_sensors = [
      self._build_contact_sensor(i, frame, body)
      for i, (frame, body) in enumerate(zip(frames, cfg.contact_bodies, strict=True))
    ]
    self._point_sensors = []
    if cfg.model == "per_contact":
      self._point_sensors = [
        self._build_contact_sensor(i, frame, body, points=True)
        for i, (frame, body) in enumerate(zip(frames, cfg.contact_bodies, strict=True))
      ]
    self._all_contacts = self._contact_sensors + self._point_sensors
    self._taxel_pos: torch.Tensor | None = None
    self._neighbors: torch.Tensor | None = None
    self._sole_profile: torch.Tensor | None = None
    self._contact_offsets: torch.Tensor | None = None
    self._inset: float = 0.0
    self._correction: CopCorrection | None = None
    self._weight = 1.0
    self._history: torch.Tensor | None = None  # [H, B, F, 3], newest first
    self._fresh: torch.Tensor | None = None  # [B] history to refill at next sense
    self._lag_steps: tuple[int, ...] | None = None
    self._since_sense = 0.0
    self._cop_offset: torch.Tensor | None = None  # [B, F, 2] metres

  def _build_contact_sensor(
    self, index: int, frame: ObjRef, body: str, *, points: bool = False
  ) -> ContactSensor:
    return ContactSensor(
      ContactSensorCfg(
        name=f"{self.cfg.name}_{'points' if points else 'contact'}{index}",
        primary=ContactMatch(
          mode=self.cfg.contact_mode, pattern=f"^{body}$", entity=frame.entity
        ),
        secondary=self.cfg.contact_secondary,
        # A world-frame force needs the contact frame, so per-contact slots read it.
        fields=("found", "force", "pos", "normal", "tangent")
        if points
        else ("found", "force", "pos"),
        reduce="maxforce" if points else "netforce",
        num_slots=self.cfg.contact_slots if points else 1,
        global_frame=points,
      )
    )

  @property
  def data(self) -> TactileFootData:
    """Raycast data with per-taxel forces."""
    return super().data  # type: ignore[return-value]

  @property
  def num_taxels(self) -> int:
    """Number of taxels per foot."""
    return self.num_rays_per_frame

  def edit_spec(self, scene_spec: mujoco.MjSpec, entities: dict[str, Entity]) -> None:
    super().edit_spec(scene_spec, entities)
    for sensor in self._all_contacts:
      sensor.edit_spec(scene_spec, entities)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    for sensor in self._all_contacts:
      sensor.initialize(mj_model, model, data, device)
    pattern = self.cfg.pattern
    assert isinstance(pattern, TaxelPatternCfg)
    self._taxel_pos = pattern.taxel_positions(device)
    self._neighbors = nearest_neighbors(self._taxel_pos, self.cfg.num_neighbors)
    if self.cfg.sole_profile is not None:
      if len(self.cfg.sole_profile) != self._taxel_pos.shape[0]:
        raise ValueError(
          f"Sensor '{self.cfg.name}': sole_profile has {len(self.cfg.sole_profile)} "
          f"heights for {self._taxel_pos.shape[0]} taxels."
        )
      self._sole_profile = torch.tensor(self.cfg.sole_profile, device=device)
    if self.cfg.contact_height_offsets is not None:
      if len(self.cfg.contact_height_offsets) != self._taxel_pos.shape[0]:
        raise ValueError("contact_height_offsets needs one offset per taxel.")
      self._contact_offsets = torch.tensor(
        self.cfg.contact_height_offsets, device=device
      )
    self._inset = pattern.inset
    if self.cfg.cop_correction is not None:
      self._init_correction(mj_model, device)

  def _init_correction(self, mj_model: mujoco.MjModel, device: str) -> None:
    assert self.cfg.cop_correction is not None
    self._correction = CopCorrection.load(self.cfg.cop_correction, device)
    F = self.num_frames
    if self._correction.num_feet != F:
      raise ValueError(
        f"Sensor '{self.cfg.name}': cop_correction is for "
        f"{self._correction.num_feet} feet, the sensor has {F} frames."
      )
    # The model's force input is over the weight of the robot the feet belong to.
    root = int(mj_model.body_rootid[self._frame_infos[0][2]])
    gravity = float(torch.tensor(mj_model.opt.gravity).norm())
    self._weight = float(mj_model.body_subtreemass[root]) * gravity
    # Enough slots for the longest lag even if every physics step were sensed.
    longest = max(self._correction.lags, default=0.0)
    slots = 1 + math.ceil(longest / float(mj_model.opt.timestep) - 1e-6)
    assert self._distances is not None
    B = self._distances.shape[0]
    self._history = torch.zeros(slots, B, F, 3, device=device)
    self._fresh = torch.ones(B, dtype=torch.bool, device=device)
    self._cop_offset = torch.zeros(B, F, 2, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    for sensor in self._all_contacts:
      sensor.reset(env_ids)
    if self._fresh is not None:
      self._fresh[slice(None) if env_ids is None else env_ids] = True

  def update(self, dt: float) -> None:
    super().update(dt)
    for sensor in self._all_contacts:
      sensor.update(dt)
    self._since_sense += dt

  def postprocess_rays(self) -> None:
    super().postprocess_rays()
    if self._correction is not None:
      self._update_correction()

  def _update_correction(self) -> None:
    """Add this sense to the history and evaluate the correction.

    Once per environment step the history moves by one slot. A sense without
    physics in between (after a reset, or from a viewer) replaces the newest slot.
    Environments reset since the last sense fill their whole history with the
    current values, so their lag terms start at zero, as at the start of a
    training clip.
    """
    assert self._correction is not None and self._history is not None
    assert self._fresh is not None and self._frame_pos_w is not None
    assert self._frame_quat_w is not None
    frame_mat = matrix_from_quat(self._frame_quat_w)
    normal_force, cop, _ = self._sole_resultant(self._frame_pos_w, frame_mat)
    now = torch.cat([cop * 1e3, (normal_force / self._weight).unsqueeze(-1)], -1)
    if self._since_sense > 0.0:
      if self._lag_steps is None:
        self._lag_steps = self._steps_of_lags(self._since_sense)
      self._history = self._history.roll(1, dims=0)
      self._since_sense = 0.0
    self._history[0] = now
    self._history = torch.where(
      self._fresh[None, :, None, None], now.unsqueeze(0), self._history
    )
    self._fresh.zero_()
    steps = self._lag_steps or (0,) * len(self._correction.lags)
    offset = self._correction(lag_differences(self._history, steps)) * 1e-3
    full = self._correction.min_force
    start = self.cfg.cop_correction_fade * full
    share = ((normal_force - start) / (full - start)).clamp(0.0, 1.0)
    self._cop_offset = offset * share.unsqueeze(-1)

  def _steps_of_lags(self, period: float) -> tuple[int, ...]:
    """The correction's lags in senses ``period`` seconds apart."""
    assert self._correction is not None and self._history is not None
    steps = tuple(round(lag / period) for lag in self._correction.lags)
    for lag, k in zip(self._correction.lags, steps, strict=True):
      if k < 1 or k >= self._history.shape[0] or abs(k * period - lag) > 1e-6:
        raise ValueError(
          f"Sensor '{self.cfg.name}': the cop_correction lag of {lag} s is not a "
          f"whole number of {period} s environment steps."
        )
    return steps

  def _contact_resultant(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Net force ``[B, F, 3]``, its point of action ``[B, F, 3]`` and a loaded mask."""
    forces, points, found = [], [], []
    for sensor in self._contact_sensors:
      contact = sensor.data
      assert contact.force is not None and contact.pos is not None
      assert contact.found is not None
      forces.append(contact.force[:, 0])
      points.append(contact.pos[:, 0])
      found.append(contact.found[:, 0] > 0)
    return torch.stack(forces, dim=1), torch.stack(points, dim=1), torch.stack(found, 1)

  def _sole_resultant(
    self, frame_pos_w: torch.Tensor, frame_mat: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normal force ``[B, F]``, solver centre of pressure in the sole frame
    ``[B, F, 2]`` (zero when unloaded) and the sole normal ``[B, F, 3]``."""
    sole_normal_w = -frame_mat[..., 2]  # Points out of the sole.
    force_w, point_w, loaded = self._contact_resultant()
    # The contact normal is compressive, so its sign convention does not matter.
    normal_force = (force_w * sole_normal_w).sum(dim=-1).abs() * loaded
    offset_w = point_w - frame_pos_w
    contact_cop = torch.einsum("bfji,bfj->bfi", frame_mat, offset_w)[..., :2]
    contact_cop = torch.where(
      (normal_force > 0.0).unsqueeze(-1), contact_cop, torch.zeros_like(contact_cop)
    )
    return normal_force, contact_cop, sole_normal_w

  def _compute_data(self) -> TactileFootData:
    raw = super()._compute_data()
    assert self._taxel_pos is not None and self._neighbors is not None
    cfg = self.cfg
    F, N = self.num_frames, self.num_rays_per_frame
    B = raw.distances.shape[0]

    frame_mat = matrix_from_quat(raw.frame_quat_w)  # [B, F, 3, 3]
    normal_force, contact_cop, sole_normal_w = self._sole_resultant(
      raw.frame_pos_w, frame_mat
    )

    distances = raw.distances.view(B, F, N)
    hit = distances >= 0
    gaps = torch.where(
      hit, distances - self._inset, torch.full_like(distances, torch.inf)
    )
    surface_normal_w = raw.normals_w.view(B, F, N, 3)
    alignment = -(surface_normal_w * sole_normal_w.unsqueeze(-2)).sum(dim=-1)

    if self._point_sensors:
      points, loads = [], []
      for i, sensor in enumerate(self._point_sensors):
        contact = sensor.data
        assert contact.force is not None and contact.pos is not None
        assert contact.found is not None
        offset = contact.pos - raw.frame_pos_w[:, i, None, :]
        points.append(offset @ frame_mat[:, i, :, :2])
        projected = (contact.force * sole_normal_w[:, i, None, :]).sum(-1).abs()
        loads.append(projected * (contact.found > 0))
      taxels = distribute_contact_forces(
        normal_force,
        gaps,
        alignment,
        self._taxel_pos,
        self._neighbors,
        torch.stack(points, 1),
        torch.stack(loads, 1),
        self._sole_profile,
        cfg,
        self._contact_offsets,
      )
    else:
      sole_gaps = gaps if self._sole_profile is None else gaps + self._sole_profile
      taxels = distribute_resultant_force(
        normal_force,
        sole_gaps,
        alignment,
        self._neighbors,
        cfg.gap_decay,
        cfg.normal_power,
        cfg.diffusion,
      )

    correction = (
      torch.zeros_like(contact_cop) if self._cop_offset is None else self._cop_offset
    )
    if cfg.model != "resultant_raycast":
      taxels = match_center_of_pressure(
        taxels,
        self._taxel_pos,
        contact_cop + correction,
        cfg.tilt_limit,
        cfg.newton_iterations,
      )

    total = taxels.sum(dim=-1, keepdim=True)
    cop = (taxels.unsqueeze(-1) * self._taxel_pos).sum(dim=-2) / total.clamp_min(1e-9)
    cop = torch.where(total > 0.0, cop, torch.zeros_like(cop))
    area = (taxels > cfg.contact_threshold).float().mean(dim=-1)

    return TactileFootData(
      **vars(raw),
      taxel_force=taxels,
      taxel_gap=gaps,
      normal_force=normal_force,
      cop_b=cop,
      contact_cop_b=contact_cop,
      cop_correction_b=correction,
      contact_area=area,
      taxel_pos_b=self._taxel_pos,
    )
