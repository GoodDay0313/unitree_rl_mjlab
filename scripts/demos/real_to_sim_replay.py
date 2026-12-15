"""Replay a real G1 walk in physics and read each foot's GRF and centre of pressure.

The sim does not run a policy here. It follows the motion recorded in a rosbag of
the real robot, so the two walk in step and their foot forces can be compared
sample by sample:

- joints: PD on the recorded ``/joint_states`` positions with the real robot's
  gains, plus the recorded joint torque (``effort``) and the PD's velocity term as
  feedforward;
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

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from scipy.signal import butter, sosfiltfilt

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.entity import Entity
from mjlab.sensor.footrix_calibration import NEWTONS_PER_COUNT, SOLE_PROFILE
from mjlab.sensor.footrix_layout import footrix_taxel_points
from mjlab.sensor.tactile_foot_sensor import (
  distribute_resultant_force,
  match_center_of_pressure,
  nearest_neighbors,
)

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


def read_bag(path: Path) -> Bag:
  from mcap.reader import make_reader
  from mcap_ros2.decoder import DecoderFactory

  js_t, q, qd, eff, names = [], [], [], [], None
  imu_t, quat, gyro = [], [], []
  tax: dict[str, tuple[list, list]] = {k: ([], []) for k in TAXEL_TOPICS}
  ctrl_t, t_first = [], None
  topics = ["/joint_states", "/imu_broadcaster/imu", *TAXEL_TOPICS]
  topics.append("/lower_body_controller/debug")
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
  )


def gains(name: str) -> tuple[float, float]:
  if name in OTHER_GAINS:
    return OTHER_GAINS[name]
  for key, kpkd in (*LEG_GAINS.items(), *OTHER_GAINS.items()):
    if f"_{key}_joint" in name:
      return kpkd
  return ARM_GAINS


def build_model(cfg: ReplayConfig) -> mujoco.MjModel:
  """mjlab's G1 (collisions, armature, effort limits) on a floor, real PD gains."""
  spec = Entity(get_g1_robot_cfg()).spec
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05]
  )
  spec.option.timestep = cfg.timestep
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations, spec.option.ls_iterations = 10, 20
  m = spec.compile()
  for a in range(m.nu):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0])
    kp, kd = (cfg.gain_scale * g for g in gains(name or ""))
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
  kd_j = np.array([gains(n)[1] * cfg.gain_scale for n in bag.names])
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
      log["grf"][i] = grf
      for f in range(2):
        if grf[f, 2] > 1.0:
          pw = mom[f] / grf[f, 2]
          r = d.site_xmat[sites[f]].reshape(3, 3)
          log["cop"][i, f] = (r.T @ (pw - d.site_xpos[sites[f]]))[:2]

  # -- real CoP and summary -----------------------------------------------------
  pts = np.asarray(footrix_taxel_points())
  tl = log["t"] + bag.t0
  sim_taxels = taxel_forces(log["grf"], log["cop"], log["site_pos"], log["site_mat"])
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
  )
  print(f"saved {cfg.out}")
  if cfg.plot is not None:
    plot(cfg.plot, log["t"], sim_fz, real_fz, log["cop"], real_cop, a / weight)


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
