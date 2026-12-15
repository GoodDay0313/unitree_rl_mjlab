"""Calibrate the simulated FOOTRIX insoles against a rosbag of the real robot.

Reads a rosbag2 MCAP recorded with ``locomanip_deploy`` (two ``paxini_sensor``
insoles, ``/imu_broadcaster/imu``, ``/joint_states``, ``/lower_body_controller/cmd_vel``
and ``/robot_description``) and prints two things for
``mjlab.sensor.footrix_calibration``:

1. Newtons per raw taxel count. While the robot walks its mean vertical acceleration
   is zero, so the mean of both insoles' summed counts carries the robot's weight.
   The single-support ratio (one foot reads zero) is printed per foot as a check.
2. The sole profile: a height in metres per taxel that, added to the ray-cast gap
   in :class:`~mjlab.sensor.TactileFootSensor`, makes the simulated distribution on
   flat ground look like the measured one. It is fitted by maximum likelihood of the
   model ``softmax(-profile / gap_decay + tilt . xy)``, where ``tilt`` matches each
   frame's centre of pressure, which is what the sensor computes on flat ground.

Run with the bag of a walk on flat ground:

  uv sync --extra foxglove
  uv run python scripts/tools/calibrate_footrix.py path/to/flat_0.mcap

Pass ``--validate other.mcap`` to score the result on a second bag (e.g. gravel).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from mjlab.sensor import footrix_layout
from mjlab.sensor.tactile_foot_sensor import (
  distribute_resultant_force,
  match_center_of_pressure,
  nearest_neighbors,
)

GRAVITY = 9.81
SENSORS = ("/paxini_0/taxels", "/paxini_1/taxels")
TOPICS = (
  *SENSORS,
  "/imu_broadcaster/imu",
  "/joint_states",
  "/lower_body_controller/cmd_vel",
  "/robot_description",
)


@dataclass(frozen=True)
class CalibrateConfig:
  bag: tyro.conf.Positional[Path]
  """MCAP file of a walk on flat ground (standing before or after is fine)."""
  validate: Path | None = None
  """Optional second MCAP to score the calibration on."""
  mass: float | None = None
  """Robot mass in kg. Defaults to the sum of ``/robot_description``'s link masses."""
  gap_decay: float = 0.002
  """``TactileFootSensorCfg.gap_decay`` the profile is fitted for, in metres."""
  min_force: float = 50.0
  """Frames whose foot carries less than this many newtons are left out of the fit."""
  iterations: int = 400
  """Adam steps of the profile fit."""


@dataclass
class Recording:
  """Both insoles on one clock, plus what the calibration needs from the robot."""

  time: np.ndarray  # [T] seconds since the bag start.
  counts: np.ndarray  # [T, 2, N] normal counts, left foot first.
  walking: np.ndarray  # [T] the velocity command is nonzero.
  mass: float | None  # From the URDF, if the bag has one.


def read_bag(path: Path) -> Recording:
  taxels: dict[str, tuple[list[float], list[np.ndarray]]] = {
    t: ([], []) for t in SENSORS
  }
  cmd_t: list[float] = []
  cmd: list[float] = []
  joint_t: list[float] = []
  knees: list[tuple[float, float]] = []
  urdf = ""
  with open(path, "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _, channel, message, msg in reader.iter_decoded_messages(topics=list(TOPICS)):
      stamp = message.log_time * 1e-9
      topic = channel.topic
      if topic in taxels:
        taxels[topic][0].append(stamp)
        taxels[topic][1].append(np.asarray(msg.data, np.float32).reshape(-1, 3)[:, 2])
      elif topic == "/lower_body_controller/cmd_vel":
        cmd_t.append(stamp)
        cmd.append(abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z))
      elif topic == "/joint_states":
        names = list(msg.name)
        if "left_knee_joint" in names and "right_knee_joint" in names:
          joint_t.append(stamp)
          knees.append(
            (
              msg.position[names.index("left_knee_joint")],
              msg.position[names.index("right_knee_joint")],
            )
          )
      elif topic == "/robot_description":
        urdf = msg.data

  t0_stamps, t0_counts = taxels[SENSORS[0]]
  t1_stamps, t1_counts = taxels[SENSORS[1]]
  if not t0_stamps or not t1_stamps:
    raise SystemExit(f"{path}: needs both {SENSORS[0]} and {SENSORS[1]}.")
  time = np.asarray(t0_stamps)
  other = np.searchsorted(np.asarray(t1_stamps), time).clip(0, len(t1_stamps) - 1)
  counts = np.stack([np.asarray(t0_counts), np.asarray(t1_counts)[other]], axis=1)

  # paxini_<n> follows the USB adapter order, not the foot. A foot unloads when its
  # knee bends to swing, so its load is anticorrelated with its own knee angle.
  knee = np.asarray(knees)
  bend = np.stack([np.interp(time, joint_t, knee[:, i]) for i in range(2)], axis=1)
  load = counts.sum(axis=-1)
  corr = [
    [np.corrcoef(load[:, s], bend[:, k])[0, 1] for k in range(2)] for s in range(2)
  ]
  swapped = corr[0][1] + corr[1][0] < corr[0][0] + corr[1][1]
  if swapped:
    counts = counts[:, ::-1]
  print(
    f"{path.name}: {len(time)} frames over {time[-1] - time[0]:.1f} s, left foot is "
    f"{SENSORS[1] if swapped else SENSORS[0]}"
  )

  walking = np.interp(time, cmd_t, cmd) > 1e-3 if cmd_t else np.zeros(len(time), bool)
  mass = None
  if urdf:
    root = ET.fromstring(urdf)
    masses = [float(m.get("value", 0.0)) for m in root.iter("mass")]
    mass = sum(masses)
  return Recording(time - time[0], counts, walking, mass)


def newtons_per_count(rec: Recording, weight: float) -> float:
  """Weight over the mean summed counts while walking."""
  total = rec.counts.sum(axis=(1, 2))
  walking = rec.walking & (total > 0)
  if walking.sum() < 100:
    raise SystemExit("Too little walking (nonzero cmd_vel) in the bag.")
  scale = weight / total[walking].mean()
  print(f"  walking: {walking.sum()} frames, {scale:.3f} N/count")
  for foot, name in enumerate(("left", "right")):
    own = rec.counts[:, foot].sum(-1)
    lifted = rec.counts[:, 1 - foot].sum(-1) == 0
    # The other foot reads zero for 9 frames in a row: a real swing, not a flicker.
    lifted = np.convolve(lifted, np.ones(9), "same") == 9
    single = walking & lifted & (own > 0)
    if single.sum() > 50:
      print(
        f"  {name} single support: {single.sum()} frames, "
        f"{weight / own[single].mean():.3f} N/count"
      )
  return float(scale)


def loaded_frames(rec: Recording, scale: float, min_force: float) -> torch.Tensor:
  """``[M, N]`` counts of every foot frame carrying more than ``min_force``."""
  feet = rec.counts.reshape(-1, rec.counts.shape[-1])
  return torch.tensor(feet[feet.sum(-1) * scale > min_force], dtype=torch.float64)


def tilted(
  logits: torch.Tensor, xy: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
  """``softmax(logits + tilt . xy)`` with ``tilt`` solved so each row's CoP is
  ``target``. The tilt is not differentiated: at the optimum the likelihood is
  stationary in it."""
  tilt = torch.zeros_like(target)
  with torch.no_grad():
    for _ in range(30):
      weight = torch.softmax(logits + tilt @ xy.T, dim=-1)
      mean = weight @ xy
      centered = xy.unsqueeze(0) - mean.unsqueeze(1)
      cov = torch.einsum("mn,mni,mnj->mij", weight, centered, centered)
      cov = cov + 1e-10 * torch.eye(2, dtype=cov.dtype)
      step = torch.linalg.solve(cov, (target - mean).unsqueeze(-1)).squeeze(-1)
      tilt = tilt + step
  return torch.softmax(logits + tilt @ xy.T, dim=-1)


def fit_profile(frames: torch.Tensor, xy: torch.Tensor, cfg: CalibrateConfig):
  share = frames / frames.sum(-1, keepdim=True)
  target = share @ xy
  logits = torch.zeros(xy.shape[0], dtype=torch.float64, requires_grad=True)
  optimizer = torch.optim.Adam([logits], lr=0.05)
  for _ in range(cfg.iterations):
    model = tilted(logits, xy, target)
    loss = -(share * torch.log(model + 1e-12)).sum(-1).mean()
    loss = loss + 1e-3 * logits.pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  logits = logits.detach()
  return (logits.max() - logits) * cfg.gap_decay  # Metres, lowest taxel at zero.


def score(frames: torch.Tensor, scale: float, profile: torch.Tensor | None, cfg) -> str:
  """Run the sensor's own distribution on flat ground and compare with the bag."""
  xy = torch.tensor(footrix_layout.footrix_taxel_points(), dtype=torch.float32)
  counts = frames.float()
  force = counts.sum(-1) * scale
  share = counts / counts.sum(-1, keepdim=True)
  gaps = (
    torch.zeros_like(counts) if profile is None else profile.float().expand_as(counts)
  )
  neighbors = nearest_neighbors(xy, 4)
  taxels = distribute_resultant_force(
    force, gaps, torch.ones_like(counts), neighbors, gap_decay=cfg.gap_decay
  )
  taxels = match_center_of_pressure(taxels, xy, share @ xy)
  real = share * force.unsqueeze(-1)
  l1 = (taxels / force.unsqueeze(-1) - share).abs().sum(-1).mean() / 2
  return (
    f"L1 {l1:.3f}, contact area {(taxels > 0.5).float().mean():.2f} "
    f"(real {(real > 0.5).float().mean():.2f}), peak taxel "
    f"{taxels.max(-1).values.mean():.1f} N (real {real.max(-1).values.mean():.1f} N)"
  )


def main(cfg: CalibrateConfig) -> None:
  rec = read_bag(cfg.bag)
  mass = cfg.mass or rec.mass
  if mass is None:
    raise SystemExit("No /robot_description in the bag: pass --mass.")
  print(f"  robot mass {mass:.3f} kg")
  scale = newtons_per_count(rec, mass * GRAVITY)

  xy = torch.tensor(footrix_layout.footrix_taxel_points(), dtype=torch.float64)
  frames = loaded_frames(rec, scale, cfg.min_force)
  order = torch.randperm(len(frames), generator=torch.Generator().manual_seed(0))
  split = len(order) * 2 // 3
  train, held_out = frames[order[:split]], frames[order[split:]]
  profile = fit_profile(train, xy, cfg)

  print(f"  flat, held out, uniform sole: {score(held_out, scale, None, cfg)}")
  print(f"  flat, held out, fitted profile: {score(held_out, scale, profile, cfg)}")
  if cfg.validate is not None:
    other = loaded_frames(read_bag(cfg.validate), scale, cfg.min_force)
    print(f"  {cfg.validate.name}, uniform sole: {score(other, scale, None, cfg)}")
    print(f"  {cfg.validate.name}, fitted profile: {score(other, scale, profile, cfg)}")

  millimetres = ", ".join(f"{1000 * float(v):.1f}" for v in profile)
  print(f"\nNEWTONS_PER_COUNT = {scale:.2f}")
  print(f"SOLE_PROFILE_MM = ({millimetres})")


if __name__ == "__main__":
  main(tyro.cli(CalibrateConfig))
