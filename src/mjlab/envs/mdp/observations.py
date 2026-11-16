"""Useful methods for MDP observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, RayCastSensor, TactileFootSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


##
# Root state.
##


def base_lin_vel(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b


def base_ang_vel(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_ang_vel_b


def projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b


##
# Joint state.
##


def joint_pos_rel(
  env: ManagerBasedRlEnv,
  biased: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  jnt_ids = asset_cfg.joint_ids
  joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
  return joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]


def joint_vel_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_vel is not None
  jnt_ids = asset_cfg.joint_ids
  return asset.data.joint_vel[:, jnt_ids] - default_joint_vel[:, jnt_ids]


##
# Actions.
##


def last_action(env: ManagerBasedRlEnv, action_name: str | None = None) -> torch.Tensor:
  if action_name is None:
    return env.action_manager.action
  return env.action_manager.get_term(action_name).raw_action


##
# Commands.
##


def generated_commands(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return command


##
# Sensors.
##


def builtin_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Get observation from a built-in sensor by name."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, BuiltinSensor)
  return sensor.data


def projected_gravity_from_sensor(
  env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
  """Projected gravity from a ``framezaxis`` up-vector sensor.

  The sensor is expected to output the world Z-axis expressed in the sensor's frame
  (e.g. ``framezaxis`` with ``objtype=body objname=world`` and ``reftype=site``). That
  is the body-frame "up" vector, so it is negated to point along gravity.

  Unlike :func:`projected_gravity`, which uses the root body orientation, this reads
  the sensor's site frame and therefore reflects IMU site pose randomization.
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, BuiltinSensor)
  return -sensor.data


def height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  offset: float = 0.0,
  miss_value: float | None = None,
) -> torch.Tensor:
  """Height scan from a raycast sensor.

  Returns the height of the sensor frame above each hit point.
  Supports multi-frame sensors: each ray uses its own frame's Z.

  Args:
    env: The environment.
    sensor_name: Name of a RayCastSensor in the scene.
    offset: Constant offset subtracted from heights.
    miss_value: Value to use for rays that miss (distance < 0).
      Defaults to the sensor's ``max_distance``.

  Returns:
    Tensor of shape [B, N] where N = num_frames * num_rays_per_frame.
    Rays are ordered frame-major (all rays for frame 0, then frame 1, etc.).
  """
  sensor: RayCastSensor = env.scene[sensor_name]
  if miss_value is None:
    miss_value = sensor.cfg.max_distance

  data = sensor.data
  F, N = sensor.num_frames, sensor.num_rays_per_frame
  B = data.distances.shape[0]

  # Each ray's height = its frame's Z - hit Z. For single-frame sensors (F=1) this
  # reduces to the original pos_w[:, 2] - hit_z broadcast.
  frame_z = data.frame_pos_w[:, :, 2:3]  # [B, F, 1]
  hit_z = data.hit_pos_w[..., 2].view(B, F, N)  # [B, F, N]
  heights = (frame_z - hit_z - offset).view(B, F * N)

  miss_mask = data.distances < 0
  return torch.where(miss_mask, torch.full_like(heights, miss_value), heights)


##
# Tactile.
##


def _body_weight(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> float:
  asset: Entity = env.scene[asset_cfg.name]
  mass = env.sim.mj_model.body_subtreemass[asset.indexing.root_body_id]
  return float(mass) * abs(float(env.sim.mj_model.opt.gravity[2]))


def tactile_foot_features(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  max_force_ratio: float = 1.5,
  min_force_ratio: float = 0.05,
) -> torch.Tensor:
  """Compressed tactile features per foot, after TactileStep (arXiv 2609.28959).

  Per foot: net normal force over body weight clipped to ``[0, max_force_ratio]``,
  contact-area ratio in ``[0, 1]``, and the centre of pressure normalized by the
  taxel layout's half extents and clipped to ``[-1, 1]``. The centre of pressure is
  zeroed while the normalized force is below ``min_force_ratio``.

  Args:
    env: The environment.
    sensor_name: Name of a TactileFootSensor in the scene.
    asset_cfg: Entity whose total weight normalizes the force.
    max_force_ratio: Upper clip on force over body weight.
    min_force_ratio: Force over body weight below which a foot counts as unloaded.

  Returns:
    Tensor of shape [B, F * 4], foot-major: force, area, cop_x, cop_y.
  """
  sensor: TactileFootSensor = env.scene[sensor_name]
  data = sensor.data
  force = (data.normal_force / _body_weight(env, asset_cfg)).clamp(0.0, max_force_ratio)
  half_extent = data.taxel_pos_b.abs().amax(dim=0).clamp_min(1e-6)
  cop = (data.cop_b / half_extent).clamp(-1.0, 1.0)
  cop = torch.where(
    (force >= min_force_ratio).unsqueeze(-1), cop, torch.zeros_like(cop)
  )
  features = torch.cat(
    [force.unsqueeze(-1), data.contact_area.clamp(0.0, 1.0).unsqueeze(-1), cop], dim=-1
  )
  return features.flatten(start_dim=1)


def tactile_foot_taxels(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Raw taxel forces over body weight.

  Args:
    env: The environment.
    sensor_name: Name of a TactileFootSensor in the scene.
    asset_cfg: Entity whose total weight normalizes the forces.

  Returns:
    Tensor of shape [B, F * N], foot-major.
  """
  sensor: TactileFootSensor = env.scene[sensor_name]
  taxels = sensor.data.taxel_force / _body_weight(env, asset_cfg)
  return taxels.flatten(start_dim=1)
