"""Tests for the tactile foot sensor and its observations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from conftest import get_test_device, make_scene_and_sim

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import (
  ObjRef,
  TactileFootSensorCfg,
  TaxelPatternCfg,
  footrix_calibration,
  footrix_layout,
)
from mjlab.sensor.cop_correction import CopCorrection, lag_differences
from mjlab.sensor.tactile_foot_sensor import (
  TactileFootSensor,
  TactileModel,
  distribute_contact_forces,
  distribute_resultant_force,
  match_center_of_pressure,
  nearest_neighbors,
  terrain_relief,
)
from mjlab.sim import SimulationCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.config.g1.env_cfgs import (
  footrix_sensor_cfg,
  unitree_g1_flat_tactile_env_cfg,
)

# A 0.2 m x 0.08 m plate resting on the ground. The plate weighs 2 kg and carries a
# 2 kg point load 0.08 m ahead of its centre, so the plate's weight is 39.24 N and
# its static centre of pressure sits 0.04 m ahead of the sole site.
LOADED_PLATE_XML = """
  <mujoco>
    <worldbody>
      <geom name="ground" type="plane" size="5 5 0.1"/>
      <body name="foot" pos="0 0 0.012">
        <freejoint name="free_joint"/>
        <geom name="plate" type="box" size="0.1 0.04 0.01" mass="2.0"/>
        <geom name="load" type="sphere" size="0.01" pos="0.08 0 0.02" mass="2.0"
          contype="0" conaffinity="0"/>
        <site name="sole" pos="0 0 -0.01"/>
      </body>
    </worldbody>
  </mujoco>
"""

# The same plate, loaded at the back, resting on a step whose edge is at x = 0.03.
# The front of the sole hangs over a 0.2 m drop.
PLATE_OVER_EDGE_XML = """
  <mujoco>
    <worldbody>
      <geom name="ground" type="plane" size="5 5 0.1"/>
      <geom name="step" type="box" size="1 1 0.1" pos="-0.97 0 0.1"/>
      <body name="foot" pos="0 0 0.212">
        <freejoint name="free_joint"/>
        <geom name="plate" type="box" size="0.1 0.04 0.01" mass="2.0"/>
        <geom name="load" type="sphere" size="0.01" pos="-0.08 0 0.02" mass="2.0"
          contype="0" conaffinity="0"/>
        <site name="sole" pos="0 0 -0.01"/>
      </body>
    </worldbody>
  </mujoco>
"""

PLATE_WEIGHT = 4.0 * 9.81


def _plate_sensor_cfg(
  model: TactileModel = "resultant_wrench",
) -> TactileFootSensorCfg:
  return TactileFootSensorCfg(
    name="tactile",
    frame=(ObjRef(type="site", name="sole", entity="robot"),),
    contact_bodies=("foot",),
    pattern=TaxelPatternCfg(size=(0.18, 0.06), resolution=0.02),
    model=model,
  )


def _settle(xml: str, cfg: TactileFootSensorCfg, device: str, steps: int = 300):
  scene, sim = make_scene_and_sim(
    device, xml, (cfg,), num_envs=2, sim_cfg=SimulationCfg(njmax=64)
  )
  for _ in range(steps):
    sim.step()
  sim.sense()
  sensor: TactileFootSensor = scene["tactile"]
  return sensor.data


@pytest.fixture(scope="module")
def device():
  return get_test_device()


def _grid(device: str) -> torch.Tensor:
  x = torch.linspace(-0.05, 0.13, 8, device=device)
  y = torch.linspace(-0.03, 0.03, 5, device=device)
  return torch.cartesian_prod(x, y)


def test_relief_excludes_slope_and_missing_rays():
  xy = _grid("cpu")
  gaps = (xy[:, 0] * 0.25 - xy[:, 1] * 0.1 + 0.015).repeat(3, 1)
  gaps[0, :4] = torch.inf
  gaps[1, ::2] += 0.006
  gaps[2] = torch.inf
  relief = terrain_relief(gaps, xy)
  assert relief[0] < 1e-6 and relief[2] == 0
  assert relief[1] > 0.002


def test_local_contacts_preserve_separated_peaks_and_force():
  xy = _grid("cpu")
  neighbors = nearest_neighbors(xy, 4)
  # Same total force and centroid, different support points.
  centres = torch.tensor([[[-0.03, 0.0], [0.11, 0.0]], [[0.04, 0.0]] * 2])
  loads = torch.tensor([[50.0, 50.0], [100.0, 0.0]])
  gaps = torch.zeros(2, 40)
  gaps[:, ::2] += 0.007
  gaps[:, -1] = torch.inf
  force = torch.tensor([100.0, 100.0])
  cfg = _plate_sensor_cfg("per_contact")

  def run(loads, gaps):
    return distribute_contact_forces(
      force, gaps, torch.ones_like(gaps), xy, neighbors, centres, loads, None, cfg
    )

  local = run(loads, gaps)
  torch.testing.assert_close(local.sum(-1), force)
  assert (local >= 0).all() and (local[:, -1] == 0).all()
  middle = (xy[:, 0] - 0.04).abs() < 0.025
  assert local[1, middle].sum() > local[0, middle].sum() + 30
  # Use the net force as the budget even with truncated, unequal contact slots.
  unequal = run(torch.tensor([[30.0, 5.0], [0.0, 0.0]]), gaps)
  torch.testing.assert_close(unequal.sum(-1), force)
  assert unequal[0, xy[:, 0] < 0.04].sum() > 70
  # No relief, or no rays at all: the resultant distribution.
  plane = torch.zeros_like(gaps)
  expected = distribute_resultant_force(force, plane, torch.ones_like(plane), neighbors)
  torch.testing.assert_close(run(loads, plane), expected)
  torch.testing.assert_close(run(loads, torch.full_like(gaps, torch.inf)), expected)
  force.zero_()
  assert run(loads, gaps).count_nonzero() == 0


def test_contact_model_is_the_resultant_model_on_any_plane():
  # The G1's calibrated flat behaviour survives per-contact mode, including the
  # midfoot offsets, for a sole tilted up to 31 degrees against the ground.
  cfg = footrix_sensor_cfg(per_contact=True)
  assert cfg.contact_height_offsets is not None
  xy = torch.tensor(footrix_layout.footrix_taxel_points(), dtype=torch.float64)
  neighbors = nearest_neighbors(xy, cfg.num_neighbors)
  profile = torch.tensor(footrix_calibration.SOLE_PROFILE, dtype=torch.float64)
  offsets = torch.tensor(cfg.contact_height_offsets, dtype=torch.float64)
  slope = torch.tensor([[0.0, 0.0], [0.35, 0.3], [-0.6, 0.2]], dtype=torch.float64)
  gaps = 0.003 + slope @ (xy - xy.min(0).values).T
  facing = torch.ones_like(gaps)
  force = torch.tensor([300.0, 150.0, 80.0], dtype=torch.float64)
  target = torch.tensor([[-0.02, 0.0], [0.05, 0.01], [-0.06, -0.01]]).double()
  contacts = torch.tensor([[-0.05, 0.01], [0.06, -0.02]]).double().expand(3, 2, 2)
  loads = torch.tensor([[40.0, 60.0]] * 3, dtype=torch.float64)

  resultant = distribute_resultant_force(
    force, gaps + profile, facing, neighbors, cfg.gap_decay, 1.0, cfg.diffusion
  )
  contact = distribute_contact_forces(
    force, gaps, facing, xy, neighbors, contacts, loads, profile, cfg, offsets
  )
  torch.testing.assert_close(contact, resultant)
  torch.testing.assert_close(
    match_center_of_pressure(contact, xy, target),
    match_center_of_pressure(resultant, xy, target),
  )


def test_contact_load_does_not_leak_down_a_step():
  # A 12 mm drop at x = 40 mm with the only contact on the upper side. The
  # resultant model's blend spills load onto the lower taxels next to the edge.
  xy = _grid("cpu")
  neighbors = nearest_neighbors(xy, 4)
  lower = xy[:, 0] > 0.04
  gaps = torch.where(lower, 0.012, 0.0).unsqueeze(0)
  facing = torch.ones_like(gaps)
  force = torch.tensor([50.0])
  cfg = _plate_sensor_cfg("per_contact")
  contact = distribute_contact_forces(
    force,
    gaps,
    facing,
    xy,
    neighbors,
    torch.tensor([[[0.0, 0.0]]]),
    torch.tensor([[50.0]]),
    None,
    cfg,
  )
  resultant = distribute_resultant_force(force, gaps, facing, neighbors)
  torch.testing.assert_close(contact.sum(-1), force)
  assert resultant[0, lower].sum() > 1.0
  assert contact[0, lower].sum() < 0.01


def test_rough_diffusion_widens_the_blend_only_with_relief():
  xy = _grid("cpu")
  neighbors = nearest_neighbors(xy, 4)
  # About 2 mm RMS of relief, with steps below the blend's edge height.
  rough = torch.zeros(1, 40)
  rough[0, ::2] = 0.004
  force = torch.tensor([60.0])
  points, loads = torch.tensor([[[0.04, 0.0]]]), torch.tensor([[60.0]])

  def run(gaps, rough_diffusion):
    cfg = _plate_sensor_cfg("per_contact")
    cfg.rough_diffusion = rough_diffusion
    return distribute_contact_forces(
      force, gaps, torch.ones_like(gaps), xy, neighbors, points, loads, None, cfg
    )

  narrow, wide = run(rough, None), run(rough, 0.9)
  torch.testing.assert_close(wide.sum(-1), force)
  assert wide.max() < 0.9 * narrow.max()
  plane = torch.zeros_like(rough)
  torch.testing.assert_close(run(plane, 0.9), run(plane, None))


def test_center_of_pressure_beyond_the_support_leaves_the_rest_as_residual():
  # All the load sits near the heel; the contact centroid asks for 0.3 m, beyond
  # the front row at 0.13 m. The capped tilt leans the load forward but cannot
  # reach it, and the rest stays as a finite residual.
  xy = _grid("cpu")
  neighbors = nearest_neighbors(xy, 4)
  gaps = torch.zeros(1, 40)
  gaps[0, ::2] = 0.006
  cfg = _plate_sensor_cfg("per_contact")
  taxels = distribute_contact_forces(
    torch.tensor([80.0]),
    gaps,
    torch.ones_like(gaps),
    xy,
    neighbors,
    torch.tensor([[[-0.04, 0.0]]]),
    torch.tensor([[80.0]]),
    None,
    cfg,
  )
  matched = match_center_of_pressure(taxels, xy, torch.tensor([[0.3, 0.0]]))
  assert torch.isfinite(matched).all() and (matched >= 0).all()
  torch.testing.assert_close(matched.sum(-1), torch.tensor([80.0]))
  before, after = (taxels @ xy)[0] / 80.0, (matched @ xy)[0] / 80.0
  assert before[0] < 0.0 and 0.05 < after[0] <= xy[:, 0].max()
  assert 0.17 <= 0.3 - after[0] < 0.25
  assert after[1].abs() < 0.002


def test_contact_model_ignores_non_finite_slots_and_rays(device):
  xy = _grid(device)
  neighbors = nearest_neighbors(xy, 4)
  gaps = torch.zeros(2, 40, device=device)
  gaps[:, ::2] = 0.006
  gaps[:, 3] = torch.nan
  force = torch.tensor([70.0, 30.0], device=device)
  points = torch.tensor(
    [[[0.0, 0.0], [torch.nan, 0.0], [0.1, 0.0]], [[0.05, 0.0], [0.0, 0.0], [0, 0]]],
    device=device,
  )
  loads = torch.tensor(
    [[30.0, 50.0, torch.inf], [20.0, -5.0, torch.nan]], device=device
  )
  cfg = _plate_sensor_cfg("per_contact")

  def run(points, loads):
    return distribute_contact_forces(
      force, gaps, torch.ones_like(gaps), xy, neighbors, points, loads, None, cfg
    )

  taxels = run(points, loads)
  assert torch.isfinite(taxels).all() and (taxels >= 0).all()
  assert (taxels[:, 3] == 0).all()
  torch.testing.assert_close(taxels.sum(-1), force)
  # Only the first slot of each foot is valid.
  torch.testing.assert_close(taxels, run(points[:, :1], loads[:, :1]))


def test_contact_model_keeps_load_over_two_raised_pads(device):
  # Narrow pads at opposite ends leave the central 8 cm unsupported. Their
  # contact forces must still balance the eccentric load at x = 40 mm.
  pads = """
    <geom name="back" type="box" pos="-0.07 0 0.005" size="0.025 0.05 0.005"/>
    <geom name="front" type="box" pos="0.07 0 0.005" size="0.025 0.05 0.005"/>
  """
  xml = LOADED_PLATE_XML.replace('<body name="foot"', pads + '<body name="foot"')
  xml = xml.replace('pos="0 0 0.012"', 'pos="0 0 0.022"')
  data = _settle(xml, _plate_sensor_cfg("per_contact"), device)
  x = data.taxel_pos_b[:, 0]
  assert (data.taxel_force[..., x.abs() < 0.04].sum(-1) < 0.05 * PLATE_WEIGHT).all()
  assert (data.taxel_force[..., x > 0.04].sum(-1) > 0.65 * PLATE_WEIGHT).all()
  assert (data.taxel_force[..., x < -0.04].sum(-1) > 0.08 * PLATE_WEIGHT).all()
  assert (data.cop_b[..., 0] - 0.04).abs().max() < 0.004


def test_contact_parameters_are_validated():
  with pytest.raises(ValueError, match="rough_diffusion"):
    TactileFootSensorCfg(name="test", frame=(), rough_diffusion=1.2)
  with pytest.raises(ValueError, match="contact_sigma"):
    TactileFootSensorCfg(name="test", frame=(), contact_sigma=0.0)
  with pytest.raises(ValueError, match="relief_range"):
    TactileFootSensorCfg(name="test", frame=(), relief_range=(0.002, 0.001))
  with pytest.raises(ValueError, match="contact_prior_power"):
    TactileFootSensorCfg(name="test", frame=(), contact_prior_power=0.0)


def test_distribution_follows_gap_and_facing_and_conserves_force(device):
  points = _grid(device)
  neighbors = nearest_neighbors(points, 4)
  assert neighbors.shape == (40, 4)
  ones = torch.ones(40, device=device)
  force = torch.tensor(100.0, device=device)

  flat = distribute_resultant_force(force, torch.full_like(ones, 1e-3), ones, neighbors)
  torch.testing.assert_close(flat, torch.full_like(ones, 2.5))

  # Front half hangs 3 cm above the surface: it carries nothing before the blend
  # and only what the blend leaks after it. The total is conserved either way.
  gaps = torch.where(points[:, 0] > 0.04, 0.03, 0.0)
  edge = distribute_resultant_force(force, gaps, ones, neighbors, diffusion=0.0)
  assert edge.sum().item() == pytest.approx(100.0, rel=1e-5)
  assert edge[gaps > 0].sum().item() < 1e-3
  blended = distribute_resultant_force(force, gaps, ones, neighbors, diffusion=0.3)
  assert blended.sum().item() == pytest.approx(100.0, rel=1e-5)
  assert blended[gaps > 0].sum() > edge[gaps > 0].sum()

  # Rays that hit nothing carry nothing; a surface facing away carries nothing.
  missed = torch.where(points[:, 0] > 0.04, torch.inf, 0.0)
  out = distribute_resultant_force(force, missed, ones, neighbors, diffusion=0.0)
  assert out[torch.isinf(missed)].sum().item() == 0.0
  facing = (points[:, 1] <= 0).float()
  out = distribute_resultant_force(
    force, torch.zeros(40, device=device), facing, neighbors, diffusion=0.0
  )
  assert out[facing == 0].sum().item() == 0.0
  assert out.sum().item() == pytest.approx(100.0, rel=1e-5)

  # No force in, no force out. A loaded foot that sees nothing stays conserved.
  zero = distribute_resultant_force(force * 0.0, gaps, ones, neighbors)
  assert zero.abs().sum().item() == 0.0
  blind = distribute_resultant_force(
    force, torch.full_like(ones, torch.inf), ones, neighbors
  )
  assert blind.sum().item() == pytest.approx(100.0, rel=1e-5)


def test_center_of_pressure_match_is_batched_and_keeps_total_and_support(device):
  points = _grid(device)
  uniform = torch.full((3, 40), 2.5, device=device)
  targets = torch.tensor([[0.04, 0.0], [0.10, 0.015], [-0.03, -0.02]], device=device)
  tilted = match_center_of_pressure(uniform, points, targets, iterations=8)
  assert (tilted >= 0).all()
  torch.testing.assert_close(tilted.sum(dim=-1), uniform.sum(dim=-1), rtol=1e-5, atol=0)
  cop = (tilted.unsqueeze(-1) * points).sum(dim=-2) / tilted.sum(dim=-1, keepdim=True)
  torch.testing.assert_close(cop, targets, atol=2e-4, rtol=0)

  # Unsupported taxels stay at zero; the centre moves within the supported part.
  supported = torch.where(points[:, 0] > 0.04, 0.0, 5.0)
  target = torch.tensor([0.02, 0.01], device=device)
  out = match_center_of_pressure(supported, points, target, iterations=8)
  assert out[supported == 0].sum().item() == 0.0
  assert out.sum().item() == pytest.approx(supported.sum().item(), rel=1e-5)
  torch.testing.assert_close(
    (out.unsqueeze(-1) * points).sum(0) / out.sum(), target, atol=2e-4, rtol=0
  )

  # A centre outside the sole cannot be met: finite, conserved, leaning toward it.
  far = match_center_of_pressure(
    uniform[0], points, torch.tensor([0.5, 0.0], device=device)
  )
  assert torch.isfinite(far).all()
  assert far.sum().item() == pytest.approx(100.0, rel=1e-5)
  assert ((far * points[:, 0]).sum() / far.sum()).item() > 0.11
  # Unloaded feet and non-finite targets pass through unchanged.
  zeros = torch.zeros(40, device=device)
  torch.testing.assert_close(match_center_of_pressure(zeros, points, target), zeros)
  nan = torch.full((2,), torch.nan, device=device)
  torch.testing.assert_close(
    match_center_of_pressure(uniform[0], points, nan), uniform[0]
  )


def test_config_validation():
  frame = (ObjRef(type="site", name="sole", entity="robot"),)
  with pytest.raises(ValueError, match="one body per frame"):
    TactileFootSensorCfg(name="t", frame=frame).build()
  bad: dict[str, Any] = {"model": "pressure"}
  with pytest.raises(ValueError, match="unknown model"):
    TactileFootSensorCfg(name="t", frame=frame, contact_bodies=("foot",), **bad)
  with pytest.raises(ValueError, match="gap_decay"):
    TactileFootSensorCfg(name="t", frame=frame, contact_bodies=("foot",), gap_decay=0.0)
  explicit = TaxelPatternCfg(points=((0.0, 0.0), (0.05, 0.0), (0.0, 0.02)), inset=0.02)
  offsets, directions = explicit.generate_rays(None, "cpu")
  assert offsets.shape == (3, 3) and (offsets[:, 2] == 0.02).all()
  assert (directions == torch.tensor([0.0, 0.0, -1.0])).all()


def test_plate_taxels_sum_to_weight_and_match_the_center_of_pressure(device):
  data = _settle(LOADED_PLATE_XML, _plate_sensor_cfg(), device)
  assert data.taxel_force.shape == (2, 1, 40)
  assert data.taxel_pos_b.shape == (40, 2)
  for env in range(2):
    assert data.normal_force[env, 0].item() == pytest.approx(PLATE_WEIGHT, rel=0.02)
    assert data.taxel_force[env, 0].sum().item() == pytest.approx(
      PLATE_WEIGHT, rel=0.02
    )
    # The solver's centre of pressure sits under the centre of mass, 4 cm ahead,
    # and the taxel distribution reproduces it.
    assert data.contact_cop_b[env, 0, 0].item() == pytest.approx(0.04, abs=0.003)
    assert data.cop_b[env, 0, 0].item() == pytest.approx(0.04, abs=0.003)
    assert abs(data.cop_b[env, 0, 1].item()) < 0.003
  assert (data.taxel_force >= 0).all()
  assert torch.isfinite(data.taxel_gap).all() and data.taxel_gap.abs().max() < 0.002
  front = data.taxel_pos_b[:, 0] > 0
  assert data.taxel_force[0, 0, front].sum() > 2 * data.taxel_force[0, 0, ~front].sum()


def test_plain_raycast_model_spreads_a_flat_contact_evenly(device):
  data = _settle(LOADED_PLATE_XML, _plate_sensor_cfg("resultant_raycast"), device)
  assert data.taxel_force[0, 0].sum().item() == pytest.approx(PLATE_WEIGHT, rel=0.02)
  # Equal gaps carry no information about where the load sits.
  assert abs(data.cop_b[0, 0, 0].item()) < 0.005
  assert data.contact_cop_b[0, 0, 0].item() == pytest.approx(0.04, abs=0.003)
  assert data.contact_area[0, 0].item() == pytest.approx(1.0)


def test_taxels_over_an_edge_carry_almost_nothing(device):
  cfg = _plate_sensor_cfg("resultant_raycast")
  cfg.diffusion = 0.0
  data = _settle(PLATE_OVER_EDGE_XML, cfg, device)
  overhang = data.taxel_pos_b[:, 0] > 0.04
  assert torch.isinf(data.taxel_gap[0, 0, overhang]).all()
  assert torch.isfinite(data.taxel_gap[0, 0, ~overhang]).all()
  assert data.taxel_force[0, 0].sum().item() == pytest.approx(PLATE_WEIGHT, rel=0.02)
  assert data.taxel_force[0, 0, overhang].sum().item() == 0.0


def test_sole_profile_unloads_raised_taxels_on_flat_ground(device):
  # Raise the plate's side rows by 6 mm. On flat ground every ray gap is equal, so
  # only the profile says where the load goes.
  cfg = _plate_sensor_cfg("resultant_raycast")
  cfg.diffusion = 0.0
  pattern = cfg.pattern
  assert isinstance(pattern, TaxelPatternCfg)
  positions = pattern.taxel_positions("cpu")
  side = positions[:, 1].abs() > 0.02
  cfg.sole_profile = tuple(0.006 if s else 0.0 for s in side.tolist())
  data = _settle(LOADED_PLATE_XML, cfg, device)
  force = data.taxel_force[0, 0]
  assert force.sum().item() == pytest.approx(PLATE_WEIGHT, rel=0.02)
  # exp(-6 mm / 2 mm): each raised taxel takes 5% of a flat one's share.
  assert force[side].max() < 0.06 * force[~side].min()
  # The ray-cast gaps themselves are reported unchanged.
  assert data.taxel_gap.abs().max() < 0.002


def test_sole_profile_validation():
  frame = (ObjRef(type="site", name="sole", entity="robot"),)
  with pytest.raises(ValueError, match="sole_profile must be"):
    TactileFootSensorCfg(
      name="t", frame=frame, contact_bodies=("foot",), sole_profile=(0.0, -0.001)
    )
  cfg = _plate_sensor_cfg()
  cfg.sole_profile = (0.0,) * 3  # The plate pattern has 40 taxels.
  with pytest.raises(ValueError, match="3 heights for 40 taxels"):
    make_scene_and_sim("cpu", LOADED_PLATE_XML, (cfg,), num_envs=1)


def test_footrix_calibration_matches_the_layout():
  assert len(footrix_calibration.SOLE_PROFILE) == footrix_layout.NUM_TAXELS
  assert min(footrix_calibration.SOLE_PROFILE) == 0.0
  assert max(footrix_calibration.SOLE_PROFILE) < 0.02
  assert 0.2 < footrix_calibration.NEWTONS_PER_COUNT < 1.0
  cfg = unitree_g1_flat_tactile_env_cfg()
  tactile = next(s for s in cfg.scene.sensors if s.name == "foot_tactile")
  assert isinstance(tactile, TactileFootSensorCfg)
  assert tactile.sole_profile == footrix_calibration.SOLE_PROFILE


def test_unloaded_foot_reads_zero(device):
  # One step after release from 0.5 m the plate is in free fall, far from the ground.
  xml = LOADED_PLATE_XML.replace('pos="0 0 0.012"', 'pos="0 0 0.5"')
  data = _settle(xml, _plate_sensor_cfg(), device, steps=1)
  assert data.normal_force.abs().sum().item() == 0.0
  assert data.taxel_force.abs().sum().item() == 0.0
  assert torch.isinf(data.taxel_gap).all()
  assert data.cop_b.abs().sum().item() == 0.0 and data.contact_area.sum().item() == 0.0


def test_footrix_points_keep_the_driver_order_and_fit_the_g1_sole():
  points = footrix_layout.footrix_taxel_points()
  assert footrix_layout.COUNTS == (47, 41, 66)
  assert len(points) == footrix_layout.NUM_TAXELS == 154
  # Taxel i is driver taxel i: driver (x, y) mm -> foot (y - centre, x) m.
  for m, (_, module) in enumerate(footrix_layout.MODULES):
    first = footrix_layout.MODULE_SLICES[m].start
    for i, (x_mm, y_mm) in enumerate(module):
      fx, fy = points[first + i]
      assert fx == pytest.approx((y_mm - footrix_layout.LENGTH_CENTER_MM) * 1e-3)
      assert fy == pytest.approx(x_mm * 1e-3)
  xy = torch.tensor(points)
  # Heel module behind the forefoot module, toes along +x.
  heel, _, fore = (xy[s] for s in footrix_layout.MODULE_SLICES)
  assert heel[:, 0].max() < fore[:, 0].min()
  # Centred on the G1 foot site: within the sole capsules, which span
  # x in [-0.104, 0.102] and y in [-0.036, 0.036] around the site, to 2 mm.
  assert xy[:, 0].min() > -0.106 and xy[:, 0].max() < 0.104
  assert xy[:, 1].abs().max() < 0.038
  mirrored = torch.tensor(footrix_layout.footrix_taxel_points(mirror=True))
  torch.testing.assert_close(mirrored, xy * torch.tensor([1.0, -1.0]))


@pytest.mark.slow
def test_g1_tactile_task_observes_both_feet() -> None:
  cfg = unitree_g1_flat_tactile_env_cfg()
  cfg.scene.num_envs = 2
  cfg.observations["actor"].enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  for _ in range(25):
    env.step(torch.zeros(env.action_space.shape, device=env.device))

  obs = env.observation_manager.compute_group("actor")
  assert isinstance(obs, torch.Tensor)
  assert env.observation_manager.active_terms["actor"][-1] == "foot_tactile"
  features = obs[:, -8:].view(2, 2, 4)

  sensor: TactileFootSensor = env.scene["foot_tactile"]
  data = sensor.data
  assert data.taxel_force.shape == (2, 2, footrix_layout.NUM_TAXELS)
  torch.testing.assert_close(
    data.taxel_force.sum(dim=-1), data.normal_force, rtol=1e-4, atol=1e-3
  )
  # Standing on both feet: together they carry about the robot's weight.
  robot = env.scene["robot"]
  weight = float(env.sim.mj_model.body_subtreemass[robot.indexing.root_body_id]) * 9.81
  total = data.normal_force.sum(dim=-1)
  assert ((total > 0.6 * weight) & (total < 1.6 * weight)).all()
  torch.testing.assert_close(
    features[..., 0], (data.normal_force / weight).clamp(0, 1.5), rtol=1e-4, atol=1e-4
  )
  assert (features[..., 1] >= 0).all() and (features[..., 1] <= 1).all()
  assert (features[..., 2:].abs() <= 1).all()
  env.close()


@pytest.mark.slow
def test_rough_g1_tactile_rays_and_loads(device):
  cfg = load_env_cfg("Mjlab-Velocity-Rough-Tactile-Unitree-G1", play=True)
  cfg.scene.num_envs = 2
  cfg.seed = 17
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    env.reset()
    for _ in range(15):
      env.step(torch.zeros(env.action_space.shape, device=device))
    sensor: TactileFootSensor = env.scene["foot_tactile"]
    data = sensor.data
    assert data.taxel_force.shape == (2, 2, 154)
    assert torch.isfinite(data.taxel_force).all() and (data.taxel_force >= 0).all()
    assert data.normal_force.max() > 50
    torch.testing.assert_close(
      data.taxel_force.sum(-1), data.normal_force, rtol=1e-4, atol=1e-3
    )
    # A plane under a tilted foot also gives varying gaps. Remove that plane.
    gaps = data.taxel_gap[data.taxel_gap.isfinite().all(-1)]
    design = torch.cat([data.taxel_pos_b, torch.ones(154, 1, device=device)], 1)
    residual = gaps - (gaps @ torch.linalg.pinv(design).T) @ design.T
    assert residual.std(-1).max() > 0.0005
    for group in ("actor", "critic"):
      assert env.observation_manager.active_terms[group][-1] == "foot_tactile"
  finally:
    env.close()


def test_cop_correction_walks_complete_trees(tmp_path):
  # One foot, one tree per axis, depth 2. Axis 0 splits on input 0 at 1.0 and
  # then on input 2 at 0.5; axis 1 is a single leaf, padded with left turns.
  inf = float("inf")
  path = tmp_path / "trees.npz"
  np.savez(
    path,
    feature=np.array([[[[0, 2, 2]], [[0, 0, 0]]]]),
    threshold=np.array([[[[1.0, 0.5, 0.5]], [[inf, inf, inf]]]]),
    leaf=np.array([[[[1.0, 2.0, 3.0, 4.0]], [[7.0, 7.0, 7.0, 7.0]]]]),
    baseline=np.array([[10.0, 0.0]]),
    lags=np.array([]),
    min_force=np.array(50.0),
  )
  correction = CopCorrection.load(path)
  assert correction.depth == 2 and correction.num_inputs == 3
  inputs = torch.tensor([[[0.0, 0, 0]], [[0.0, 0, 1]], [[2.0, 0, 0]], [[2.0, 0, 1]]])
  expected = torch.tensor([[[11.0, 7]], [[12.0, 7]], [[13.0, 7]], [[14.0, 7]]])
  torch.testing.assert_close(correction(inputs), expected)


def test_footrix_cop_correction_file():
  correction = CopCorrection.load(footrix_calibration.COP_CORRECTION)
  assert correction.num_feet == 2
  assert correction.lags == (0.02, 0.06, 0.1)
  # A foot carrying half the weight under the site, standing still.
  inputs = torch.tensor([0.0, 0.0, 0.5, *[0.0] * 9]).expand(2, 12)
  assert correction(inputs).abs().max() < 40.0


@pytest.mark.slow
def test_g1_cop_correction_uses_policy_step_history() -> None:
  cfg = unitree_g1_flat_tactile_env_cfg()
  cfg.scene.sensors = tuple(
    footrix_sensor_cfg(per_contact=False, cop_correction=True)
    if s.name == "foot_tactile"
    else s
    for s in cfg.scene.sensors or ()
  )
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  sensor: TactileFootSensor = env.scene["foot_tactile"]
  correction = CopCorrection.load(footrix_calibration.COP_CORRECTION, env.device)
  robot = env.scene["robot"]
  weight = float(env.sim.mj_model.body_subtreemass[robot.indexing.root_body_id]) * 9.81

  env.reset()
  history = []
  for step in range(12):
    if step:
      env.step(torch.zeros(env.action_space.shape, device=env.device))
    data = sensor.data
    now = torch.cat(
      [data.contact_cop_b * 1e3, (data.normal_force / weight)[..., None]], -1
    )
    history.insert(0, now)
    # Lags of 20, 60 and 100 ms are 1, 3 and 5 steps at 50 Hz; before the first
    # steps the history holds the reset state.
    padded = torch.stack(history + [history[-1]] * 6)
    offset = correction(lag_differences(padded, (1, 3, 5))) * 1e-3
    share = ((data.normal_force - 25.0) / 25.0).clamp(0.0, 1.0)
    torch.testing.assert_close(
      data.cop_correction_b, offset * share[..., None], rtol=1e-4, atol=1e-6
    )
  # Standing on both feet, the taxels are tilted to the corrected point.
  data = sensor.data
  assert (data.normal_force > 100.0).all()
  assert data.cop_correction_b.abs().max() > 1e-3
  torch.testing.assert_close(
    data.cop_b, data.contact_cop_b + data.cop_correction_b, rtol=0.0, atol=2e-3
  )
  env.close()
