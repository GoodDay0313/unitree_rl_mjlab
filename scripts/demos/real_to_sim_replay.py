"""Replay a real G1 walk in physics and read each foot's GRF and centre of pressure.

The sim does not run a policy here. It follows the motion recorded in a rosbag of
the real robot, so the two walk in step and their foot forces can be compared
sample by sample:

- joints: PD on the recorded ``/joint_states`` positions with the real robot's
  gains (the ankles' halved by default, see ``ankle_gain_scale``), plus the
  recorded joint torque (``effort``) and the PD's velocity term as feedforward;
- pelvis: the bag has no odometry. Its orientation is the IMU's (heading zeroed at
  the start) and its position is rebuilt by pinning the loaded foot's sole to the
  floor (the loaded foot is the one the real insoles see carrying more weight). A
  6-D spring-damper on the pelvis pulls the free-floating base towards that pose.
  This assist force is logged: where it is a small share of the weight, the feet
  carry the robot and the sim GRF is the physics' own.

Each foot's ground reaction force is summed from its contacts with the floor, and
its centre of pressure is the force-weighted contact point, in the foot sole frame
(the ``left_foot`` / ``right_foot`` sites; x to the toes, y to the left), which is
also the frame of the FOOTRIX taxels. The real side comes from the insoles: the
summed taxel counts times ``NEWTONS_PER_COUNT`` and their force-weighted centre.

  uv run python scripts/demos/real_to_sim_replay.py \\
    --bag path/to/testing_flat_0.mcap --out real_to_sim_flat.npz \\
    --plot real_to_sim_flat.png
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import tyro
from scipy.signal import butter, sosfiltfilt

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.entity import Entity
from mjlab.sensor.footrix_calibration import NEWTONS_PER_COUNT, SOLE_PROFILE
from mjlab.sensor.footrix_layout import MODULE_SLICES, footrix_taxel_points
from mjlab.sensor.tactile_foot_sensor import (
  TaxelPatternCfg,
  distribute_contact_forces,
  distribute_resultant_force,
  match_center_of_pressure,
  nearest_neighbors,
)
from mjlab.tasks.velocity.config.g1.env_cfgs import GravelSurfaceCfg, footrix_sensor_cfg

FEET = ("left", "right")
TAXEL_TOPICS = ("/paxini_0/taxels", "/paxini_1/taxels")
# (kp, kd) per joint on the real robot, from g1_decoupled_wbc.yaml.
LEG_GAINS = {
  "hip_pitch": (200.0, 3.0),
  "hip_roll": (200.0, 4.0),
  "hip_yaw": (200.0, 4.0),
  "knee": (250.0, 5.0),
  "ankle_pitch": (60.0, 3.0),
  "ankle_roll": (60.0, 3.0),
}
OTHER_GAINS = {
  "right_hip_pitch_joint": (150.0, 4.0),
  "right_ankle_pitch_joint": (70.0, 3.0),
  "right_ankle_roll_joint": (70.0, 3.0),
  "waist_yaw_joint": (350.0, 6.0),
  "waist_roll_joint": (300.0, 6.0),
  "waist_pitch_joint": (300.0, 6.0),
  "wrist_roll": (30.0, 1.0),
  "wrist_pitch": (30.0, 1.0),
  "wrist_yaw": (20.0, 1.0),
}
ARM_GAINS = (50.0, 2.0)  # shoulders and elbows


@dataclass
class ReplayConfig:
  bag: Path
  """Rosbag2 MCAP of the real G1 with /joint_states, the IMU and both insoles."""
  out: Path = Path("real_to_sim.npz")
  plot: Path | None = None
  """Optional figure of real vs sim GRF and CoP."""
  start_s: float | None = None
  """Start, in seconds from the bag's start. Default: 1 s after the insoles first
  carry the robot (and not before the walking controller starts), ending 1 s before
  they last do, so the hanging and lifting at either end are left out."""
  duration_s: float | None = None
  """Length in seconds. Default: to the end of the window above."""
  timestep: float = 0.002
  gain_scale: float = 1.0
  """Scales the real kp/kd of the joint PD."""
  ankle_gain_scale: float = 0.5
  """Further scales the ankles' kp/kd; 1.0 keeps the real robot's. The recorded
  torque already holds the real ankle torque, which sets the centre of pressure,
  and a stiff ankle PD that fights the floor moves it. Against 1.0, 0.5 cut the
  CoP error by 2 to 4 mm on the flat bag and by 1 to 18 mm on the gravel bag
  (seeds 0 and 1), with about the same force error."""
  effort_feedforward: bool = True
  """Add the recorded joint torque to the PD."""
  assist_kp: float = 3000.0
  """Pelvis position spring (N/m)."""
  assist_kd: float = 300.0
  assist_rot_kp: float = 300.0
  """Pelvis orientation spring (N m/rad)."""
  assist_rot_kd: float = 30.0
  newtons_per_count: float = NEWTONS_PER_COUNT
  log_hz: float = 100.0
  gravel_seed: int | None = None
  """Use a repeatable synthetic heightfield and compare four pressure models."""


@dataclass
class Bag:
  t0: float
  js_t: np.ndarray
  names: list[str]
  q: np.ndarray
  qd: np.ndarray
  effort: np.ndarray
  imu_t: np.ndarray
  quat: np.ndarray  # wxyz
  gyro: np.ndarray  # body frame
  tax_t: list[np.ndarray]  # per foot, left first
  tax: list[np.ndarray]  # per foot [T, N] normal counts
  ctrl_t: np.ndarray  # walking controller messages
  cmd_t: np.ndarray
  cmd_speed: np.ndarray


def read_bag(path: Path) -> Bag:
  from mcap.reader import make_reader
  from mcap_ros2.decoder import DecoderFactory

  js_t, q, qd, eff, names = [], [], [], [], None
  imu_t, quat, gyro = [], [], []
  tax: dict[str, tuple[list, list]] = {k: ([], []) for k in TAXEL_TOPICS}
  ctrl_t, t_first = [], None
  cmd_t, cmd_speed = [], []
  topics = ["/joint_states", "/imu_broadcaster/imu", *TAXEL_TOPICS]
  topics.append("/lower_body_controller/debug")
  topics.append("/lower_body_controller/cmd_vel")
  with open(path, "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    summary = reader.get_summary()
    if summary is not None and summary.statistics is not None:
      t_first = summary.statistics.message_start_time * 1e-9
    for _, ch, msg, m in reader.iter_decoded_messages(topics=topics):
      t = msg.log_time * 1e-9
      if ch.topic == "/joint_states":
        if names is None:
          names = list(m.name)
        if list(m.name) != names or len(m.effort) != len(names):
          continue
        js_t.append(t)
        q.append(m.position)
        qd.append(m.velocity)
        eff.append(m.effort)
      elif ch.topic == "/imu_broadcaster/imu":
        o, w = m.orientation, m.angular_velocity
        imu_t.append(t)
        quat.append([o.w, o.x, o.y, o.z])
        gyro.append([w.x, w.y, w.z])
      elif ch.topic in tax:
        tax[ch.topic][0].append(t)
        tax[ch.topic][1].append(np.asarray(m.data, np.float32).reshape(-1, 3)[:, 2])
      elif ch.topic == "/lower_body_controller/cmd_vel":
        cmd_t.append(t)
        cmd_speed.append(abs(m.linear.x) + abs(m.linear.y) + abs(m.angular.z))
      else:
        ctrl_t.append(t)
  if names is None or not imu_t or any(not v[0] for v in tax.values()):
    raise ValueError(f"{path} needs /joint_states, the IMU and both insoles.")
  js = np.asarray(js_t)
  qa = np.asarray(q)
  # paxini_<n> follows the USB adapter order, not the foot: a foot unloads when its
  # own knee bends, so the left insole is the one anticorrelated with the left knee.
  knee = qa[:, names.index("left_knee_joint")]
  corr = []
  for k in TAXEL_TOPICS:
    tt, cc = np.asarray(tax[k][0]), np.asarray(tax[k][1]).sum(1)
    corr.append(np.corrcoef(cc, np.interp(tt, js, knee))[0, 1])
  order = TAXEL_TOPICS if corr[0] < corr[1] else TAXEL_TOPICS[::-1]
  print(f"left insole: {order[0]}")
  return Bag(
    t0=t_first if t_first is not None else js[0],
    js_t=js,
    names=names,
    q=qa,
    qd=np.asarray(qd),
    effort=np.asarray(eff),
    imu_t=np.asarray(imu_t),
    quat=np.asarray(quat),
    gyro=np.asarray(gyro),
    tax_t=[np.asarray(tax[k][0]) for k in order],
    tax=[np.asarray(tax[k][1]) for k in order],
    ctrl_t=np.asarray(ctrl_t),
    cmd_t=np.asarray(cmd_t),
    cmd_speed=np.asarray(cmd_speed),
  )


def gains(name: str) -> tuple[float, float]:
  if name in OTHER_GAINS:
    return OTHER_GAINS[name]
  for key, kpkd in (*LEG_GAINS.items(), *OTHER_GAINS.items()):
    if f"_{key}_joint" in name:
      return kpkd
  return ARM_GAINS


def scaled_gains(name: str, cfg: ReplayConfig) -> tuple[float, float]:
  """The replay's (kp, kd) for a joint: the real gains times the config's scales."""
  kp, kd = gains(name)
  scale = cfg.gain_scale * (cfg.ankle_gain_scale if "ankle" in name else 1.0)
  return scale * kp, scale * kd


def build_model(cfg: ReplayConfig) -> mujoco.MjModel:
  """mjlab's G1 (collisions, armature, effort limits) on a floor, real PD gains."""
  spec = Entity(get_g1_robot_cfg()).spec
  if cfg.gravel_seed is None:
    spec.worldbody.add_geom(
      name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
    )
  else:
    spec.worldbody.add_body(name="terrain")
    surface = GravelSurfaceCfg(size=(16.0, 8.0))
    tile = surface.function(1.0, spec, np.random.default_rng(cfg.gravel_seed))
    floor = tile.geometries[0].geom
    assert floor is not None
    floor.name = "floor"
    floor.pos[:2] = 0.0
  spec.option.timestep = cfg.timestep
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations, spec.option.ls_iterations = 10, 20
  m = spec.compile()
  for a in range(m.nu):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0])
    kp, kd = scaled_gains(name or "", cfg)
    m.actuator_gainprm[a, 0] = kp
    m.actuator_biasprm[a, :3] = (0.0, -kp, -kd)
  return m


def mass_of(m: mujoco.MjModel) -> float:
  return float(m.body_subtreemass[m.body("pelvis").id])


def lowpass(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
  sos = butter(2, fc / (0.5 * fs), output="sos")
  return sosfiltfilt(sos, x, axis=0)


def yaw_of(q: np.ndarray) -> float:
  w, x, y, z = q
  return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, a, b)
  return out


def main(cfg: ReplayConfig) -> None:
  bag = read_bag(cfg.bag)
  m = build_model(cfg)
  d = mujoco.MjData(m)
  dt = m.opt.timestep

  # -- reference trajectory on the sim clock -----------------------------------
  # Default window: while the walking controller runs and the insoles carry the
  # robot (bags start and end with it hanging, where no foot is on the floor).
  tt = bag.tax_t[0]
  load = (
    bag.tax[0].sum(1) + np.interp(tt, bag.tax_t[1], bag.tax[1].sum(1))
  ) * cfg.newtons_per_count
  load = np.convolve(load, np.ones(50) / 50, mode="same")
  on = tt[load > 0.6 * mass_of(m) * 9.81]
  if len(on) == 0:
    raise ValueError("the insoles never carry the robot's weight in this bag")
  start = cfg.start_s
  if start is None:
    ctrl0 = bag.ctrl_t[0] if len(bag.ctrl_t) else bag.js_t[0]
    start = max(ctrl0, on[0] + 1.0) - bag.t0
  end = min(bag.js_t[-1], bag.imu_t[-1], *(t[-1] for t in bag.tax_t)) - bag.t0
  if cfg.start_s is None:
    end = min(end, on[-1] - 1.0 - bag.t0)
  if cfg.duration_s is not None:
    end = min(end, start + cfg.duration_s)
  t = np.arange(start, end, dt)
  tb = t + bag.t0
  print(f"replaying {start:.1f}-{end:.1f} s of the bag ({len(t)} steps)")

  def interp(ts: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(tb, ts, x[:, i]) for i in range(x.shape[1])], 1)

  q_ref, qd_ref = interp(bag.js_t, bag.q), interp(bag.js_t, bag.qd)
  tau_ref = interp(bag.js_t, bag.effort)
  quat = interp(bag.imu_t, bag.quat)
  quat /= np.linalg.norm(quat, axis=1, keepdims=True)
  yaw0 = yaw_of(quat[0])
  zrot = np.array([np.cos(-yaw0 / 2), 0.0, 0.0, np.sin(-yaw0 / 2)])
  quat = np.array([quat_mul(zrot, qq) for qq in quat])
  gyro = lowpass(interp(bag.imu_t, bag.gyro), 1 / dt, 20.0)
  fz_real = np.stack(
    [
      np.interp(tb, bag.tax_t[f], bag.tax[f].sum(1)) * cfg.newtons_per_count
      for f in range(2)
    ],
    1,
  )

  jadr = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m.njnt)}
  jids = [jadr[n] for n in bag.names]
  qadr = np.array([m.jnt_qposadr[j] for j in jids])
  vadr = np.array([m.jnt_dofadr[j] for j in jids])
  act_of = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
  aidx = np.array([act_of[j] for j in jids])
  kd_j = np.array([scaled_gains(n, cfg)[1] for n in bag.names])
  eff_lim = np.array([m.jnt_actfrcrange[j, 1] or np.inf for j in jids])
  sites = [m.site(f"{s}_foot").id for s in FEET]
  pelvis = m.body("pelvis").id

  # Pelvis position: pin the loaded foot's sole site to the floor. Done on a
  # 100 Hz grid and low-passed; the loaded foot switches with some hysteresis.
  step = max(1, round(0.01 / dt))
  grid = np.arange(0, len(t), step)
  base = np.zeros((len(grid), 3))
  stance, anchor = int(np.argmax(fz_real[0])), np.zeros(3)
  for i, k in enumerate(grid):
    d.qpos[:] = m.qpos0
    d.qpos[:3] = 0.0  # sole sites relative to the pelvis
    d.qpos[3:7] = quat[k]
    d.qpos[qadr] = q_ref[k]
    mujoco.mj_kinematics(m, d)
    rel = d.site_xpos[sites].copy()
    other = 1 - stance
    switch = fz_real[k, other] > 1.2 * fz_real[k, stance] and fz_real[k, other] > 50
    if i == 0 or switch:
      stance = other if switch else stance
      prev = base[i - 1] if i else np.zeros(3)
      anchor = np.array([prev[0] + rel[stance, 0], prev[1] + rel[stance, 1], 0.0])
    base[i] = anchor - rel[stance]
  base = lowpass(base, 1 / (dt * step), 4.0)
  pos_ref = np.stack([np.interp(t, t[grid], base[:, i]) for i in range(3)], 1)
  vel_ref = np.gradient(pos_ref, dt, axis=0)

  # -- physics ------------------------------------------------------------------
  d.qpos[:] = m.qpos0
  d.qpos[:3], d.qpos[3:7], d.qpos[qadr] = pos_ref[0], quat[0], q_ref[0]
  d.qvel[:] = 0.0
  d.qvel[vadr] = qd_ref[0]
  mujoco.mj_forward(m, d)
  floor = m.geom("floor").id
  foot_body = [m.body(f"{s}_ankle_roll_link").id for s in FEET]
  mass = mass_of(m)
  every = max(1, round(1 / (cfg.log_hz * dt)))
  n_log = (len(t) + every - 1) // every
  log = {
    "t": np.zeros(n_log),
    "grf": np.zeros((n_log, 2, 3)),
    "cop": np.full((n_log, 2, 2), np.nan),
    "assist": np.zeros((n_log, 6)),
    "q_sim": np.zeros((n_log, len(jids))),
    "base_pos": np.zeros((n_log, 3)),
    "base_quat": np.zeros((n_log, 4)),
    "site_pos": np.zeros((n_log, 2, 3)),
    "site_mat": np.zeros((n_log, 2, 3, 3)),
  }
  gravel = GravelReplay(n_log) if cfg.gravel_seed is not None else None
  f6 = np.zeros(6)
  for k in range(len(t)):
    # joints
    d.ctrl[aidx] = q_ref[k]
    ff = kd_j * qd_ref[k]
    if cfg.effort_feedforward:
      ff = ff + tau_ref[k]
    d.qfrc_applied[:] = 0.0
    d.qfrc_applied[vadr] = np.clip(ff, -eff_lim, eff_lim)
    # pelvis assist, world frame at the pelvis CoM
    p, v = d.xpos[pelvis], d.qvel[:3]
    force = cfg.assist_kp * (pos_ref[k] - p) + cfg.assist_kd * (vel_ref[k] - v)
    qerr = quat_mul(quat[k], np.array([d.qpos[3], *(-d.qpos[4:7])]))
    if qerr[0] < 0:
      qerr = -qerr
    rotvec = np.zeros(3)
    mujoco.mju_quat2Vel(rotvec, qerr, 1.0)
    rmat = d.xmat[pelvis].reshape(3, 3)
    w_err = rmat @ (gyro[k] - d.qvel[3:6])
    torque = cfg.assist_rot_kp * rotvec + cfg.assist_rot_kd * w_err
    d.xfrc_applied[pelvis] = np.r_[force, torque]
    mujoco.mj_step(m, d)

    if k % every == 0:
      i = k // every
      log["t"][i] = t[k]
      log["assist"][i] = np.r_[force, torque]
      log["q_sim"][i] = d.qpos[qadr]
      log["base_pos"][i], log["base_quat"][i] = d.qpos[:3], d.qpos[3:7]
      log["site_pos"][i] = d.site_xpos[sites]
      log["site_mat"][i] = d.site_xmat[sites].reshape(2, 3, 3)
      grf, mom = np.zeros((2, 3)), np.zeros((2, 3))
      contacts: list[list[tuple[float, np.ndarray, np.ndarray]]] = [[], []]
      for c in range(d.ncon):
        con = d.contact[c]
        g1, g2 = con.geom1, con.geom2
        if floor not in (g1, g2):
          continue
        g = g2 if g1 == floor else g1
        body = m.geom_bodyid[g]
        if body not in foot_body:
          continue
        mujoco.mj_contactForce(m, d, c, f6)
        fw = con.frame.reshape(3, 3).T @ f6[:3]
        if g1 != floor:  # the force from geom1 on geom2 is along the normal
          fw = -fw
        f = foot_body.index(body)
        grf[f] += fw
        mom[f] += con.pos * fw[2]
        if gravel is not None:
          contacts[f].append((np.linalg.norm(fw), con.pos.copy(), fw))
      log["grf"][i] = grf
      for f in range(2):
        if grf[f, 2] > 1.0:
          pw = mom[f] / grf[f, 2]
          r = d.site_xmat[sites[f]].reshape(3, 3)
          log["cop"][i, f] = (r.T @ (pw - d.site_xpos[sites[f]]))[:2]
        if gravel is not None:
          gravel.record(m, d, floor, (i, f), sites[f], contacts[f])

  # -- real CoP and summary -----------------------------------------------------
  pts = np.asarray(footrix_taxel_points())
  tl = log["t"] + bag.t0
  real_fz = np.zeros((n_log, 2))
  real_cop = np.full((n_log, 2, 2), np.nan)
  real_taxels = np.zeros((n_log, 2, len(pts)))
  for f in range(2):
    idx = np.clip(np.searchsorted(bag.tax_t[f], tl), 0, len(bag.tax_t[f]) - 1)
    c = bag.tax[f][idx]
    real_taxels[:, f] = c * cfg.newtons_per_count
    real_fz[:, f] = c.sum(1) * cfg.newtons_per_count
    ok = c.sum(1) * cfg.newtons_per_count > 20
    real_cop[ok, f] = (c[ok] @ pts) / c[ok].sum(1, keepdims=True)
  q_real = np.stack([np.interp(tl, bag.js_t, bag.q[:, j]) for j in range(len(jids))], 1)
  track = np.sqrt(np.mean((log["q_sim"] - q_real) ** 2, axis=0))
  weight = mass * 9.81
  sim_fz = log["grf"][:, :, 2]
  print(f"robot weight {weight:.0f} N")
  print(
    f"joint tracking rms: legs {np.degrees(track[:12]).mean():.2f} deg, "
    f"max {np.degrees(track).max():.2f} deg ({bag.names[int(np.argmax(track))]})"
  )
  a = np.linalg.norm(log["assist"][:, :3], axis=1)
  extra: dict[str, Any] = {}
  if gravel is not None:
    normal_load = np.abs((log["grf"] * log["site_mat"][..., 2]).sum(-1))
    models = gravel_taxels(normal_load, gravel)
    sim_taxels = models.pop("contact_midfoot")  # The rough tactile task's model.
    # Feet both insoles and sim see loaded, while the pelvis assist is small.
    compared = (real_fz > 50) & (normal_load > 50) & (a[:, None] < 0.1 * weight)
    walking = (
      np.interp(tl, bag.cmd_t, bag.cmd_speed) > 1e-3
      if bag.cmd_t.size
      else np.ones(n_log, bool)
    )
    extra = dict(
      gravel_seed=cfg.gravel_seed,
      taxel_gap=gravel.gaps,
      taxel_facing=gravel.facing,
      contact_xy=gravel.point_xy,
      contact_load=gravel.point_load,
      contact_centre=gravel.centre,
      sim_normal_force=normal_load,
      walking=walking,
      compared=compared,
      **{f"{name}_taxels": taxels for name, taxels in models.items()},
    )
    compare_gravel(
      real_taxels,
      {**models, "contact_midfoot": sim_taxels},
      normal_load,
      gravel.centre,
      compared,
      walking,
      log["t"],
      a / weight,
    )
  else:
    sim_taxels = taxel_forces(log["grf"], log["cop"], log["site_pos"], log["site_mat"])
  print(
    f"pelvis assist force: mean {a.mean() / weight * 100:.1f}% of weight, "
    f"95th pct {np.percentile(a, 95) / weight * 100:.1f}%, vertical mean "
    f"{log['assist'][:, 2].mean():+.0f} N"
  )
  print(
    f"sum of foot Fz: sim mean {sim_fz.sum(1).mean():.0f} N, real (insoles) "
    f"{real_fz.sum(1).mean():.0f} N"
  )
  for f, s in enumerate(FEET):
    both = (sim_fz[:, f] > 20) & (real_fz[:, f] > 20)
    r = np.corrcoef(sim_fz[:, f], real_fz[:, f])[0, 1]
    cx = np.corrcoef(log["cop"][both, f, 0], real_cop[both, f, 0])[0, 1]
    dx = np.nanmean(np.abs(log["cop"][both, f] - real_cop[both, f]), axis=0) * 1e3
    print(
      f"{s:5s} foot: Fz corr {r:.2f}, rms diff "
      f"{np.sqrt(np.mean((sim_fz[:, f] - real_fz[:, f]) ** 2)):.0f} N | CoP x corr "
      f"{cx:.2f}, mean |diff| x {dx[0]:.0f} mm, y {dx[1]:.0f} mm "
      f"({both.sum()} loaded samples)"
    )
  np.savez_compressed(
    cfg.out,
    t=log["t"],
    sim_grf=log["grf"],
    sim_grf_foot=np.einsum("tfji,tfj->tfi", log["site_mat"], log["grf"]),
    sim_cop=log["cop"],
    real_fz=real_fz,
    real_cop=real_cop,
    assist=log["assist"],
    q_sim=log["q_sim"],
    q_real=q_real,
    joints=np.asarray(bag.names),
    base_pos=log["base_pos"],
    base_quat=log["base_quat"],
    sim_taxels=sim_taxels,
    real_taxels=real_taxels,
    real_base_pos=pos_ref[::every],
    real_base_quat=quat[::every],
    t0=bag.t0,
    weight=weight,
    **extra,
  )
  print(f"saved {cfg.out}")
  if cfg.plot is not None:
    plot(cfg.plot, log["t"], sim_fz, real_fz, log["cop"], real_cop, a / weight)


class GravelReplay:
  """Per log sample and foot, the inputs MJLab's FOOTRIX sensor would read.

  The same rays along the sole normal from the same taxel origins, against the
  same heightfield the feet stand on, and the strongest contacts as the
  ``per_contact`` model's slots, in the sole frame.
  """

  def __init__(self, n_log: int):
    self.cfg = footrix_sensor_cfg(per_contact=True)
    pattern = self.cfg.pattern
    assert isinstance(pattern, TaxelPatternCfg)
    self.inset = pattern.inset
    self.origins = np.array([(*xy, self.inset) for xy in footrix_taxel_points()])
    self.gaps = np.full((n_log, 2, len(self.origins)), np.inf)
    self.facing = np.zeros_like(self.gaps)
    self.point_xy = np.zeros((n_log, 2, self.cfg.contact_slots, 2))
    self.point_load = np.zeros(self.point_xy.shape[:-1])
    self.centre = np.zeros((n_log, 2, 2))

  def record(
    self,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    floor: int,
    index: tuple[int, int],
    site: int,
    contacts: list[tuple[float, np.ndarray, np.ndarray]],
  ) -> None:
    """Store sample ``index = (log row, foot)`` given that foot's floor contacts
    as ``(force magnitude, world point, world force on the foot)``."""
    rot = d.site_xmat[site].reshape(3, 3)
    origin = d.site_xpos[site]
    direction = -rot[:, 2]
    normal = np.empty(3)
    for j, point in enumerate(self.origins @ rot.T + origin):
      dist = mujoco.mj_rayHfield(m, d, floor, point, direction, normal)
      if 0 <= dist <= self.cfg.max_distance:
        self.gaps[index][j] = dist - self.inset
        self.facing[index][j] = -normal @ direction
    # Like MJWarp's netforce sensor: the point is the contacts' centroid weighted
    # by force magnitude. The slots keep the strongest contacts.
    contacts.sort(key=lambda row: row[0], reverse=True)
    magnitude = sum(row[0] for row in contacts)
    if magnitude > 0:
      centroid = sum(w * p for w, p, _ in contacts) / magnitude
      self.centre[index] = (centroid - origin) @ rot[:, :2]
    for j, (_, point, force) in enumerate(contacts[: self.cfg.contact_slots]):
      self.point_xy[index][j] = (point - origin) @ rot[:, :2]
      self.point_load[index][j] = abs(force @ direction)


def gravel_taxels(force: np.ndarray, gravel: GravelReplay) -> dict[str, np.ndarray]:
  """Taxel forces ``[T, 2, N]`` of four models from the same recorded inputs.

  - ``resultant``: the flat task's model on the gravel's ray gaps.
  - ``contact``: ``per_contact`` with a fixed neighbour blend.
  - ``contact_adaptive``: the blend grows with the relief under the foot.
  - ``contact_midfoot``: also ``GRAVEL_MIDFOOT_OFFSETS``; the rough tactile task's
    model.
  """
  if not np.isfinite(gravel.gaps).any():
    raise ValueError("No FOOTRIX rays reached the gravel surface.")
  task = gravel.cfg
  variants = {
    "contact": replace(task, rough_diffusion=None, contact_height_offsets=None),
    "contact_adaptive": replace(task, contact_height_offsets=None),
    "contact_midfoot": task,
  }
  xy = torch.tensor(footrix_taxel_points(), dtype=torch.float64)
  neighbors = nearest_neighbors(xy, task.num_neighbors)
  profile = torch.tensor(SOLE_PROFILE, dtype=torch.float64)
  maps = {name: np.empty_like(gravel.gaps) for name in ("resultant", *variants)}
  inputs = (
    force,
    gravel.centre,
    gravel.gaps,
    gravel.facing,
    gravel.point_xy,
    gravel.point_load,
  )
  # Bound the [time, feet, slots, taxels] temporaries of long recordings.
  for start in range(0, len(force), 256):
    section = slice(start, start + 256)
    load, target, gaps, facing, points, loads = (
      torch.from_numpy(x[section]) for x in inputs
    )
    taxels = distribute_resultant_force(
      load,
      gaps + profile,
      facing,
      neighbors,
      task.gap_decay,
      task.normal_power,
      task.diffusion,
    )
    maps["resultant"][section] = match_center_of_pressure(taxels, xy, target).numpy()
    for name, cfg in variants.items():
      offsets = cfg.contact_height_offsets
      taxels = distribute_contact_forces(
        load,
        gaps,
        facing,
        xy,
        neighbors,
        points,
        loads,
        profile,
        cfg,
        None if offsets is None else torch.tensor(offsets, dtype=torch.float64),
      )
      maps[name][section] = match_center_of_pressure(taxels, xy, target).numpy()
  return maps


def compare_gravel(
  real: np.ndarray,
  models: dict[str, np.ndarray],
  force: np.ndarray,
  centre: np.ndarray,
  compared: np.ndarray,
  walking: np.ndarray,
  t: np.ndarray,
  assist: np.ndarray,
) -> None:
  """Print each model's average taxel map against the insoles'.

  The stones under the real feet are unknown, so the maps are compared as averages
  over the same foot samples, not frame by frame. ``early`` and ``late`` split the
  walking samples in time at their median and apply the same split to standing.
  The force error and the centre-of-pressure residual check each model against
  the sim's own net force and contact centroid.
  """
  xy = np.asarray(footrix_taxel_points())
  walk_times = t[(compared & walking[:, None]).any(1)]
  late = (t >= (np.median(walk_times) if walk_times.size else np.inf))[:, None]
  reference = real / np.maximum(real.sum(-1, keepdims=True), 1e-12)
  for segment, keep in (("walking", walking), ("standing", ~walking)):
    rows = compared & keep[:, None]
    if not rows.any():
      continue
    print(
      f"\n{segment}: {rows.sum()} loaded foot samples, pelvis assist mean "
      f"{100 * assist[rows.any(1)].mean():.1f}% of weight"
    )
    print(
      f"{'mean-map half L1':18s}{'all':>7s}{'early':>7s}{'late':>7s}"
      "  heel/mid/toe %  area  peak N  max |dF| N  CoP res mean/p95 mm"
    )
    for name, values in {"insoles": real, **models}.items():
      share = values / np.maximum(values.sum(-1, keepdims=True), 1e-12)
      distance = [
        0.5 * np.abs(share[r].mean(0) - reference[r].mean(0)).sum()
        if r.any()
        else np.nan
        for r in (rows, rows & ~late, rows & late)
      ]
      mean = share[rows].mean(0)
      regions = "/".join(f"{100 * mean[s].sum():.0f}" for s in MODULE_SLICES)
      line = (
        f"{name:18s}{distance[0]:7.3f}{distance[1]:7.3f}{distance[2]:7.3f}"
        f"  {regions:>14s}  {(values[rows] > 0.5).mean():4.2f}"
        f"  {values[rows].max(-1).mean():6.1f}"
      )
      if name != "insoles":
        error = np.abs(values[rows].sum(-1) - force[rows]).max()
        residual = 1e3 * np.linalg.norm(share[rows] @ xy - centre[rows], axis=-1)
        line += (
          f"  {error:10.1e}  {residual.mean():.2f}/{np.percentile(residual, 95):.2f}"
        )
      print(line)


def taxel_forces(
  grf: np.ndarray, cop: np.ndarray, site_pos: np.ndarray, site_mat: np.ndarray
) -> np.ndarray:
  """Per-taxel sim forces ``[T, 2, N]``, as the mjlab tactile foot sensor makes them.

  The same model as ``TactileFootSensorCfg`` with the G1 tactile task's settings
  (FOOTRIX layout and ``SOLE_PROFILE``, default decay, blend and CoP match), with the
  ray casts replaced by their closed form on a flat floor at z = 0.
  """
  pts = torch.tensor(footrix_taxel_points(), dtype=torch.float64)
  local = torch.cat([pts, torch.zeros(len(pts), 1, dtype=torch.float64)], 1)
  rot = torch.from_numpy(site_mat)  # [T, 2, 3, 3], columns are the site axes
  pos = torch.from_numpy(site_pos)
  world_z = pos[..., 2:3] + torch.einsum("tfj,nj->tfn", rot[..., 2, :], local)
  alignment = rot[..., 2, 2].unsqueeze(-1).expand_as(world_z)  # sole normal . up
  gaps = world_z / alignment.clamp_min(1e-3)
  gaps = gaps + torch.tensor(SOLE_PROFILE, dtype=torch.float64)
  sole_normal = -rot[..., :, 2]
  normal = (torch.from_numpy(grf) * sole_normal).sum(-1).abs()
  taxels = distribute_resultant_force(
    normal, gaps, alignment, nearest_neighbors(pts, 4)
  )
  target = torch.from_numpy(np.nan_to_num(cop, nan=0.0))
  taxels = match_center_of_pressure(taxels, pts, target)
  return taxels.numpy()


def plot(out, t, sim_fz, real_fz, sim_cop, real_cop, assist_share) -> None:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  real_c, sim_c, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
  fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
  rows = [
    (sim_fz[:, 0], real_fz[:, 0], "left foot Fz (N)"),
    (sim_fz[:, 1], real_fz[:, 1], "right foot Fz (N)"),
    (sim_cop[:, 0, 0] * 1e3, real_cop[:, 0, 0] * 1e3, "left CoP, heel to toe (mm)"),
    (sim_cop[:, 1, 0] * 1e3, real_cop[:, 1, 0] * 1e3, "right CoP, heel to toe (mm)"),
  ]
  for ax, (s, r, label) in zip(axes[:4], rows, strict=True):
    ax.plot(t, r, color=real_c, lw=1.4, label="real (insole)")
    ax.plot(t, s, color=sim_c, lw=1.4, label="sim (replay)")
    ax.set_ylabel(label, color=ink2)
  axes[0].legend(frameon=False, ncol=2, loc="upper right")
  axes[4].plot(t, assist_share * 100, color=ink2, lw=1.2)
  axes[4].set_ylabel("pelvis assist\n(% of weight)", color=ink2)
  axes[4].set_xlabel("time in bag (s)", color=ink2)
  for ax in axes:
    ax.grid(color=grid, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=ink2)
  fig.suptitle(
    "Real G1 walk replayed in sim: foot force and centre of pressure",
    color=ink,
    x=0.01,
    ha="left",
  )
  fig.tight_layout()
  fig.savefig(out, dpi=130)
  print(f"plot: {out}")


if __name__ == "__main__":
  main(tyro.cli(ReplayConfig))
