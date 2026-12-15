"""Lean the G1 left, right, forward and back and watch its sole taxels in Foxglove.

The robot is held by the pelvis at standing height, feet just pressed into the
ground, and tilted in turn: flat, lean left, lean right, lean forward, lean back.
Without a trained policy the G1 falls within seconds, so holding the pelvis is
what keeps the feet on the ground long enough to look.

What to expect in Foxglove, with the same image convention as the real PaXini
driver (toes up, driver x to the image's right; driver x is the foot's left, so
the image shows the sole as seen from below):

- lean left: the left foot carries more, and both feet load their left edge,
  which is on the image's right;
- lean right: the mirror image;
- lean forward: load moves toward the toes (image top);
- lean back: load moves to the heel (image bottom).

Run with:
  uv sync --extra foxglove
  uv run python scripts/demos/tactile_tilt.py

Then in Foxglove open a connection to ws://127.0.0.1:8766 and import the layout
scripts/demos/tactile_tilt_foxglove.json (layout menu > Import from file...). It
shows /sim/left_foot/image and /sim/right_foot/image, and /sim/phase names the
current tilt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import foxglove
import torch
import tyro

import mjlab
import mjlab.tasks  # noqa: F401  (populates the task registry)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import footrix_calibration
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.tactile_foxglove import (
  DEFAULT_PORT,
  FoxgloveEnvWrapper,
  TactileFoxglovePublisher,
)

TASK = "Mjlab-Velocity-Flat-Tactile-Unitree-G1"

# (name, roll sign, pitch sign). Positive roll tips the top of the robot to its
# right; positive pitch tips it forward.
PHASES = (
  ("flat", 0.0, 0.0),
  ("lean left", -1.0, 0.0),
  ("lean right", 1.0, 0.0),
  ("lean forward", 0.0, 1.0),
  ("lean back", 0.0, -1.0),
)


@dataclass(frozen=True)
class TiltConfig:
  tilt_deg: float = 3.0
  """Tilt of each lean, in degrees."""
  hold_s: float = 3.0
  """Seconds of simulated time per phase."""
  press_mm: float = 4.0
  """How far below first contact the soles are held, in millimetres."""
  viewer: Literal["auto", "native", "viser"] = "auto"
  port: int = DEFAULT_PORT
  """Foxglove WebSocket port."""
  topic_prefix: str = "/sim"
  """Topic prefix. ``""`` publishes under the real driver's names, so a Foxglove
  layout made for the robot (``/left_foot/image``, ...) shows the sim as is."""
  newtons_per_count: float = footrix_calibration.NEWTONS_PER_COUNT
  """Newtons per raw taxel count in the Foxglove taxels and image."""
  device: str | None = None


class PinnedTiltEnv:
  """Holds the robot's pelvis in place and tilts it before every step."""

  def __init__(self, env: RslRlVecEnvWrapper, cfg: TiltConfig) -> None:
    self._env = env
    self._cfg = cfg
    self.num_envs: int = env.num_envs
    base = env.unwrapped
    self._robot: Entity = base.scene["robot"]
    self._origin = base.scene.env_origins[0]
    self._step_dt: float = base.step_dt
    self._steps = 0
    self._phase = -1
    self._phase_channel = foxglove.Channel(f"{cfg.topic_prefix}/phase")
    self._height = self._standing_height()

  @property
  def device(self) -> Any:
    return self._env.device

  @property
  def cfg(self) -> Any:
    return self._env.cfg

  @property
  def unwrapped(self) -> Any:
    return self._env.unwrapped

  def get_observations(self) -> Any:
    return self._env.get_observations()

  def _pin(self, roll: float, pitch: float, height: float) -> None:
    device = self._origin.device
    quat = quat_from_euler_xyz(
      torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([0.0])
    ).to(device)
    pos = self._origin.view(1, 3) + torch.tensor([[0.0, 0.0, height]], device=device)
    self._robot.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=1))
    self._robot.write_root_link_velocity_to_sim(torch.zeros(1, 6, device=device))

  def _standing_height(self) -> float:
    """Pelvis height at which the soles sit ``press_mm`` into the ground."""
    base = self._env.unwrapped
    height = float(self._robot.data.root_link_pos_w[0, 2] - self._origin[2])
    # Hold the pelvis level in the air until the legs settle on their joint targets,
    # which sit the feet higher than the reset pose does, then measure the soles.
    zero = torch.zeros(base.action_space.shape, device=base.device)
    for _ in range(50):
      self._pin(0.0, 0.0, height)
      self._env.step(zero)
    self._pin(0.0, 0.0, height)
    # The stance every phase starts from. Without it a foot that lifts during one
    # lean lands on its toe or heel in the next and stays there.
    self._stance = self._robot.data.joint_pos.clone()
    base.sim.forward()
    site_ids, _ = self._robot.find_sites(("left_foot", "right_foot"))
    sole = float(self._robot.data.site_pos_w[0, site_ids, 2].min())
    sole -= float(self._origin[2])
    print(f"[tilt] pelvis {height:.3f} m, soles {sole * 1000:.1f} mm above ground")
    return height - sole - self._cfg.press_mm * 1e-3

  def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
    phase = int(self._steps * self._step_dt / self._cfg.hold_s) % len(PHASES)
    name, roll_sign, pitch_sign = PHASES[phase]
    if phase != self._phase:
      self._phase = phase
      self._robot.write_joint_state_to_sim(self._stance, torch.zeros_like(self._stance))
      print(f"[tilt] {name}")
    self._phase_channel.log({"phase": name})
    tilt = torch.deg2rad(torch.tensor(self._cfg.tilt_deg)).item()
    self._pin(roll_sign * tilt, pitch_sign * tilt, self._height)
    self._steps += 1
    return self._env.step(actions)

  def reset(self) -> Any:
    result = self._env.reset()
    self._steps = 0
    self._phase = -1
    return result

  def close(self) -> None:
    self._env.close()


def main(cfg: TiltConfig) -> None:
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.terminations = {}
  env_cfg.events = {}  # No pushes, no randomized start: a symmetric stance.

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  env.reset()
  publisher = TactileFoxglovePublisher(
    env,
    port=cfg.port,
    newtons_per_count=cfg.newtons_per_count,
    topic_prefix=cfg.topic_prefix,
  )
  viewer_env = FoxgloveEnvWrapper(PinnedTiltEnv(env, cfg), publisher)
  print(
    f"[INFO]: Foxglove: connect to ws://127.0.0.1:{cfg.port}, Image panels on "
    + ", ".join(f"{cfg.topic_prefix}/{name}/image" for name in publisher.names)
  )

  action_shape = env.unwrapped.action_space.shape

  def zero_policy(obs: Any) -> torch.Tensor:
    del obs
    return torch.zeros(action_shape, device=env.unwrapped.device)

  viewer = cfg.viewer
  if viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    viewer = "native" if has_display else "viser"
  if viewer == "native":
    NativeMujocoViewer(viewer_env, zero_policy).run()
  else:
    ViserPlayViewer(viewer_env, zero_policy).run()
  viewer_env.close()


if __name__ == "__main__":
  main(tyro.cli(TiltConfig, config=mjlab.TYRO_FLAGS))
