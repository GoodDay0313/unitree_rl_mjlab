from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_flat_box_env_cfg,
  unitree_g1_flat_env_cfg,
  unitree_g1_flat_tactile_env_cfg,
  unitree_g1_rough_env_cfg,
  unitree_g1_rough_tactile_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-G1",
  env_cfg=unitree_g1_rough_env_cfg(),
  play_env_cfg=unitree_g1_rough_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_env_cfg(),
  play_env_cfg=unitree_g1_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

box_rl_cfg = unitree_g1_ppo_runner_cfg()
box_rl_cfg.experiment_name = "g1_velocity_box"

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Box-Unitree-G1",
  env_cfg=unitree_g1_flat_box_env_cfg(),
  play_env_cfg=unitree_g1_flat_box_env_cfg(play=True),
  rl_cfg=box_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)

tactile_rl_cfg = unitree_g1_ppo_runner_cfg()
tactile_rl_cfg.experiment_name = "g1_velocity_tactile"

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Tactile-Unitree-G1",
  env_cfg=unitree_g1_flat_tactile_env_cfg(),
  play_env_cfg=unitree_g1_flat_tactile_env_cfg(play=True),
  rl_cfg=tactile_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)

rough_tactile_rl_cfg = unitree_g1_ppo_runner_cfg()
rough_tactile_rl_cfg.experiment_name = "g1_velocity_rough_tactile"

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Tactile-Unitree-G1",
  env_cfg=unitree_g1_rough_tactile_env_cfg(),
  play_env_cfg=unitree_g1_rough_tactile_env_cfg(play=True),
  rl_cfg=rough_tactile_rl_cfg,
  runner_cls=VelocityOnPolicyRunner,
)
