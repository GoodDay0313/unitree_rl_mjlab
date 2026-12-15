"""Tactile foot sensor: per-taxel sole forces from each foot's contact resultant.

The simulator does not resolve a pressure field under a rigid foot. It gives one
resultant per foot: a net force and the point it acts through. This sensor spreads
that resultant over a set of taxels on the sole:

1. Read the foot's net contact force and its centre of pressure from a native
   MuJoCo contact sensor (``reduce="netforce"``).
2. Cast one ray per taxel along the sole normal. Each ray returns the gap to the
   surface under that taxel and the surface normal there.
3. Weight each taxel by how well the sole faces the surface times an exponential
   decay in its gap, and normalize so the taxel forces sum to the net normal force.
4. Blend each taxel with the mean of its nearest neighbours to mimic sole
   compliance.
5. With ``model="resultant_wrench"``, tilt the distribution so its centre of pressure
   equals the foot's own.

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
from mjlab.sensor.raycast_sensor import (
  GridPatternCfg,
  PatternCfg,
  RayCastData,
  RayCastSensor,
  RayCastSensorCfg,
)
from mjlab.utils.lab_api.math import matrix_from_quat

TactileModel = Literal["resultant_wrench", "resultant_raycast"]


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
  if diffusion > 0.0 and neighbors.shape[-1] > 0:
    blended = (1.0 - diffusion) * taxels + diffusion * taxels[..., neighbors].mean(
      dim=-1
    )
    total = blended.sum(dim=-1, keepdim=True)
    taxels = torch.where(total > 0.0, blended * force / total.clamp_min(1e-12), taxels)
  return taxels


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
  ``"resultant_wrench"`` also matches the foot's centre of pressure."""

  gap_decay: float = 0.002
  """Decay length of the gap weight in metres."""

  sole_profile: tuple[float, ...] | None = None
  """Height of each taxel above the lowest part of the sole in metres, in pattern
  order. It is added to the taxel's ray-cast gap, so raised parts of a real sole
  (its rim, the arch) carry less of the load on flat ground. ``None`` is a flat
  sole. ``mjlab.sensor.footrix_calibration.SOLE_PROFILE`` is the one measured for
  the FOOTRIX insole on the G1, fitted for the default ``gap_decay``."""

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

  def __post_init__(self) -> None:
    if not isinstance(self.pattern, TaxelPatternCfg):
      raise ValueError(f"Sensor '{self.name}': pattern must be a TaxelPatternCfg.")
    if self.model not in ("resultant_wrench", "resultant_raycast"):
      raise ValueError(f"Sensor '{self.name}': unknown model {self.model!r}.")
    if self.gap_decay <= 0.0 or not 0.0 <= self.diffusion <= 1.0:
      raise ValueError(
        f"Sensor '{self.name}': gap_decay must be positive and diffusion in [0, 1]."
      )
    if self.ray_alignment != "base":
      raise ValueError(f"Sensor '{self.name}': taxel rays must rotate with the foot.")
    if self.sole_profile is not None:
      if not all(math.isfinite(h) and h >= 0.0 for h in self.sole_profile):
        raise ValueError(
          f"Sensor '{self.name}': sole_profile must be finite and nonnegative."
        )

  def build(self) -> TactileFootSensor:
    return TactileFootSensor(self)


class TactileFootSensor(RayCastSensor):
  """Per-taxel sole forces from each foot's contact resultant.

  Inherits all raycasting from :class:`RayCastSensor` and owns one native contact
  sensor per foot. Access taxel forces via ``sensor.data.taxel_force`` (shape
  ``[B, F, N]``).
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
    self._taxel_pos: torch.Tensor | None = None
    self._neighbors: torch.Tensor | None = None
    self._sole_profile: torch.Tensor | None = None
    self._inset: float = 0.0

  def _build_contact_sensor(
    self, index: int, frame: ObjRef, body: str
  ) -> ContactSensor:
    return ContactSensor(
      ContactSensorCfg(
        name=f"{self.cfg.name}_contact{index}",
        primary=ContactMatch(
          mode=self.cfg.contact_mode, pattern=f"^{body}$", entity=frame.entity
        ),
        secondary=self.cfg.contact_secondary,
        fields=("found", "force", "pos"),
        reduce="netforce",
        num_slots=1,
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
    for sensor in self._contact_sensors:
      sensor.edit_spec(scene_spec, entities)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    for sensor in self._contact_sensors:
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
    self._inset = pattern.inset

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    for sensor in self._contact_sensors:
      sensor.reset(env_ids)

  def update(self, dt: float) -> None:
    super().update(dt)
    for sensor in self._contact_sensors:
      sensor.update(dt)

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

  def _compute_data(self) -> TactileFootData:
    raw = super()._compute_data()
    assert self._taxel_pos is not None and self._neighbors is not None
    cfg = self.cfg
    F, N = self.num_frames, self.num_rays_per_frame
    B = raw.distances.shape[0]

    frame_mat = matrix_from_quat(raw.frame_quat_w)  # [B, F, 3, 3]
    sole_normal_w = -frame_mat[..., 2]  # Points out of the sole.

    distances = raw.distances.view(B, F, N)
    hit = distances >= 0
    gaps = torch.where(
      hit, distances - self._inset, torch.full_like(distances, torch.inf)
    )
    surface_normal_w = raw.normals_w.view(B, F, N, 3)
    alignment = -(surface_normal_w * sole_normal_w.unsqueeze(-2)).sum(dim=-1)

    force_w, point_w, loaded = self._contact_resultant()
    # The contact normal is compressive, so its sign convention does not matter.
    normal_force = (force_w * sole_normal_w).sum(dim=-1).abs() * loaded

    # A raised taxel sits that much farther from the surface than its ray says.
    if self._sole_profile is not None:
      sole_gaps = gaps + self._sole_profile
    else:
      sole_gaps = gaps
    taxels = distribute_resultant_force(
      normal_force,
      sole_gaps,
      alignment,
      self._neighbors,
      cfg.gap_decay,
      cfg.normal_power,
      cfg.diffusion,
    )

    offset_w = point_w - raw.frame_pos_w
    contact_cop = torch.einsum("bfji,bfj->bfi", frame_mat, offset_w)[..., :2]
    contact_cop = torch.where(
      (normal_force > 0.0).unsqueeze(-1), contact_cop, torch.zeros_like(contact_cop)
    )
    if cfg.model == "resultant_wrench":
      taxels = match_center_of_pressure(
        taxels, self._taxel_pos, contact_cop, cfg.tilt_limit, cfg.newton_iterations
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
      contact_area=area,
      taxel_pos_b=self._taxel_pos,
    )
