"""Tests for the tactile foot sensor and its observations."""

from __future__ import annotations

from typing import Any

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
from mjlab.sensor.tactile_foot_sensor import (
  TactileFootSensor,
  TactileModel,
  distribute_resultant_force,
  match_center_of_pressure,
  nearest_neighbors,
)
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_tactile_env_cfg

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
  scene, sim = make_scene_and_sim(device, xml, (cfg,), num_envs=2)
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
  # Taxel i is driver taxel i: driver (x, y) mm -> foot (y - centre, -x) m.
  for m, (_, module) in enumerate(footrix_layout.MODULES):
    first = footrix_layout.MODULE_SLICES[m].start
    for i, (x_mm, y_mm) in enumerate(module):
      fx, fy = points[first + i]
      assert fx == pytest.approx((y_mm - footrix_layout.LENGTH_CENTER_MM) * 1e-3)
      assert fy == pytest.approx(-x_mm * 1e-3)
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
