"""Unitree G1 velocity environment configurations."""

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.asset_zoo.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TactileFootSensorCfg,
  TaxelPatternCfg,
  TerrainHeightSensorCfg,
  footrix_taxel_points,
)
from mjlab.sensor.footrix_calibration import (
  COP_CORRECTION,
  GRAVEL_MIDFOOT_OFFSETS,
  SOLE_PROFILE,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import HfRandomUniformTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.terrain_generator import TerrainOutput


def unitree_g1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

  # Set raycast sensor frame to G1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  # Wire foot height scan to per-foot sites.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Rationale for std values:
  # - Knees/hip_pitch get the loosest std to allow natural leg bending during stride.
  # - Hip roll/yaw stay tighter to prevent excessive lateral sway and keep gait stable.
  # - Ankle roll is very tight for balance; ankle pitch looser for foot clearance.
  # - Waist roll/pitch stay tight to keep the torso upright and stable.
  # - Shoulders/elbows get moderate freedom for natural arm swing during walking.
  # - Wrists are loose (0.3) since they don't affect balance much.
  # Running values are ~1.5-2x walking values to accommodate larger motion range.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*hip_pitch.*": 0.3,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.35,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.2,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.15,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.15,
    r".*wrist.*": 0.3,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.6,
    r".*ankle_pitch.*": 0.35,
    r".*ankle_roll.*": 0.15,
    # Waist.
    r".*waist_yaw.*": 0.3,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.2,
    # Arms.
    r".*shoulder_pitch.*": 0.5,
    r".*shoulder_roll.*": 0.2,
    r".*shoulder_yaw.*": 0.15,
    r".*elbow.*": 0.35,
    r".*wrist.*": 0.3,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain velocity configuration."""
  cfg = unitree_g1_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  cfg.terminations.pop("out_of_terrain_bounds", None)

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


BOX_HALF_SIZE = 0.15


def get_box_spec() -> mujoco.MjSpec:
  """A free-floating box the robot can see (and bump into)."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  body.add_geom(
    name="box_geom",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(BOX_HALF_SIZE,) * 3,
    mass=2.0,
    rgba=(0.9, 0.5, 0.1, 1.0),
  )
  return spec


def unitree_g1_flat_box_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat G1 velocity task plus a box and a torso-to-box observation."""
  cfg = unitree_g1_flat_env_cfg(play=play)

  # 1. Spawn the object. Its default position is relative to each env origin.
  cfg.scene.entities["box"] = EntityCfg(
    spec_fn=get_box_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(1.5, 0.0, BOX_HALF_SIZE)),
  )

  # 2. Re-place the box at every episode reset.
  cfg.events["reset_box"] = EventTermCfg(
    func=mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": {"x": (-0.5, 0.5), "y": (-1.0, 1.0), "yaw": (-3.14, 3.14)},
      "velocity_range": {},
      "asset_cfg": SceneEntityCfg("box"),
    },
  )

  # 3. Observe the box from the torso. Both groups get it; the actor input
  # grows by 3, so checkpoints from the plain flat task are not compatible.
  box_obs = ObservationTermCfg(
    func=mdp.body_to_object_displacement,
    params={
      "object_name": "box",
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
    },
  )
  cfg.observations["actor"].terms["box_displacement"] = box_obs
  cfg.observations["critic"].terms["box_displacement"] = box_obs

  return cfg


def unitree_g1_flat_tactile_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat G1 velocity task plus sole taxels and a tactile observation."""
  cfg = unitree_g1_flat_env_cfg(play=play)
  return _add_footrix(cfg, per_contact=False)


@dataclass(kw_only=True)
class GravelSurfaceCfg(HfRandomUniformTerrainCfg):
  """Rigid gravel surrogate shared by the rough FOOTRIX task and the bag replay.

  Heights are drawn on a 25 mm lattice, 0 to 12 mm in 1 mm steps, and
  interpolated onto a 10 mm heightfield, so a foot rests on a handful of stones
  that the 154 taxel rays resolve. The stones do not move and the ground does not
  give.
  """

  noise_range: tuple[float, float] = (0.0, 0.012)
  noise_step: float = 0.001
  vertical_scale: float = 0.001
  horizontal_scale: float = 0.01
  downsampled_scale: float | None = 0.025

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    tile = super().function(difficulty, spec, rng)
    surface = tile.geometries[0]
    assert surface.hfield is not None and surface.geom is not None
    # The G1 spawns with its foot capsules 1 to 3 mm above z = 0. Stones above
    # that would start inside the feet and overflow the contact buffer, so the
    # highest stone sits 2 mm below zero and the robot drops onto the gravel.
    surface.geom.pos[2] = -surface.hfield.size[2] - 0.002
    tile.origin[2] = 0.0
    return tile


def unitree_g1_rough_tactile_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The rough G1 task on gravel, plus FOOTRIX taxels with the per-contact model."""
  cfg = unitree_g1_rough_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  # One terrain type at one difficulty, so no terrain curriculum. Play and training
  # see the same seeded gravel: 16 m by 16 m, then flat ground as on the rough
  # task, so a robot does not walk off the world within an episode.
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    num_rows=2,
    num_cols=2,
    border_width=20.0,
    sub_terrains={"gravel": GravelSurfaceCfg()},
  )
  cfg.curriculum.pop("terrain_levels", None)
  return _add_footrix(cfg, per_contact=True)


def footrix_sensor_cfg(
  *, per_contact: bool, cop_correction: bool = False
) -> TactileFootSensorCfg:
  """The FOOTRIX sensor of the G1 tactile tasks, also used by the bag replay.

  ``per_contact=False`` is the flat task's ``resultant_wrench`` model. With
  ``per_contact=True`` the load follows the solver's contacts on uneven ground
  (``model="per_contact"``). Its parameters were chosen on the first half of the
  Dec 14 gravel walk replayed over :class:`GravelSurfaceCfg` and checked on the
  second half with other terrain seeds; see ``docs/pace/TACTILE_FOOT.md``. On flat
  ground both models give the same taxels.

  ``cop_correction=True`` tilts the taxels to the solver's centre of pressure plus
  the learned offset toward the real insoles (``footrix_calibration.COP_CORRECTION``).
  Its history lags are one, three and five 50 Hz policy steps.
  """
  # 1. Add the sensor. The foot sites sit on the sole plane, under the foot's
  # collision capsules. The taxels are those of the PaXini PX-FOOTRIX insole on the
  # real robot, 154 per foot in the hardware driver's order, so taxel i here is
  # taxel i of the driver's `<sensor_name>/taxels` topic. The layout is 207 mm by
  # 75 mm and centred on the site, matching the G1 sole (206 mm by 72 mm).
  feet = ("left", "right")
  return TactileFootSensorCfg(
    name="foot_tactile",
    model="per_contact" if per_contact else "resultant_wrench",
    contact_sigma=0.032,
    contact_prior_power=0.7,
    contact_height_offsets=GRAVEL_MIDFOOT_OFFSETS if per_contact else None,
    rough_diffusion=0.4,
    frame=tuple(ObjRef(type="site", name=f"{s}_foot", entity="robot") for s in feet),
    contact_bodies=tuple(f"{s}_ankle_roll_link" for s in feet),
    contact_secondary=ContactMatch(mode="body", pattern="terrain"),
    pattern=TaxelPatternCfg(points=footrix_taxel_points()),
    # The real insole's load map on flat ground, measured on the G1.
    sole_profile=SOLE_PROFILE,
    cop_correction=COP_CORRECTION if cop_correction else None,
    include_geom_groups=(0,),
  )


def _add_footrix(
  cfg: ManagerBasedRlEnvCfg, *, per_contact: bool
) -> ManagerBasedRlEnvCfg:
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    footrix_sensor_cfg(per_contact=per_contact),
  )

  # 2. Observe it. Both groups get four numbers per foot: force over body weight,
  # contact-area ratio and the centre of pressure. The actor input grows by 8, so
  # checkpoints from the plain flat task are not compatible.
  tactile_obs = ObservationTermCfg(
    func=envs_mdp.tactile_foot_features,
    params={"sensor_name": "foot_tactile"},
  )
  cfg.observations["actor"].terms["foot_tactile"] = tactile_obs
  cfg.observations["critic"].terms["foot_tactile"] = tactile_obs

  return cfg
