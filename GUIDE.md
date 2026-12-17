# Tactile foot and real-to-sim guide

This fork adds the real G1's PaXini FOOTRIX insoles to mjlab and tools to compare
the simulation with rosbags of the real robot. This page lists what you can run and
the commands to do it. The sections are independent.

| I want to | Section | Code |
| --- | --- | --- |
| Train or play the G1 with sole taxels | [1](#1-the-tactile-g1-task) | `Mjlab-Velocity-Flat-Tactile-Unitree-G1` |
| See sim taxels in Foxglove next to the real insole | [2](#2-foxglove) | `play --foxglove True`, `scripts/demos/tactile_tilt.py` |
| Refit the insole calibration from a new bag | [3](#3-calibrate-the-insole-from-a-bag) | `scripts/tools/calibrate_footrix.py` |
| Replay a real walk in sim and get each foot's GRF and CoP | [4](#4-real-to-sim-replay) | `scripts/demos/real_to_sim_replay.py` |
| Refit the learned CoP correction from replays | [4](#4-real-to-sim-replay) | `scripts/tools/fit_footrix_cop_correction.py` |

The sensor itself is explained in [docs/pace/TACTILE_FOOT.md](docs/pace/TACTILE_FOOT.md)
and [the sensor reference](docs/source/sensors/tactile_foot_sensor.rst).

## Setup

```bash
uv sync --extra foxglove   # Foxglove streaming, plus mcap readers for rosbags
```

Run everything with `uv run`. On a machine without a display, rendering needs
`MUJOCO_GL=egl`.

### Rosbags

Sections 3 and 4 read a rosbag2 MCAP recorded with `locomanip_deploy` on the real
G1. It needs these topics:

| Topic | Used for |
| --- | --- |
| `/joint_states` (with `effort`) | joint positions, velocities, torques |
| `/imu_broadcaster/imu` | pelvis orientation, gyro, accelerometer |
| `/paxini_0/taxels`, `/paxini_1/taxels` | the two insoles, 154 x 3 counts each |
| `/lower_body_controller/debug` | when the walking controller runs |
| `/robot_description` | robot mass (calibration only; or pass `--mass`) |

Which insole is the left foot is not fixed by the topic name. Both tools find it
from the data: a foot unloads when its own knee bends.

The Dec 14 2026 bags (`testing_flat/testing_flat_0.mcap` and
`gravel_last_policy_episode/test1_last_policy_episode_0.mcap`) were used for the
numbers on this page. The flat bag has no odometry.

## 1. The tactile G1 task

```bash
uv run pytest tests/test_tactile_foot_sensor.py          # known answers + G1 task
uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero --num-envs 4
uv run train Mjlab-Velocity-Flat-Tactile-Unitree-G1 \
  --env.scene.num-envs 64 --agent.max-iterations 2     # smoke run
```

The policy observes four numbers per foot: force over body weight, contact-area
ratio, and the centre of pressure (x, y). Checkpoints of the plain flat task do not
load here (the input is 8 larger).

## 2. Foxglove

```bash
uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero --foxglove True
uv run python scripts/demos/tactile_tilt.py   # leans the held robot, no policy needed
```

Connect Foxglove to `ws://127.0.0.1:8766` and import
`scripts/demos/tactile_tilt_foxglove.json` (layout menu > Import from file). The
topics and the foot drawing match the real driver's, so `/sim/left_foot/image` can
sit next to the robot's `/left_foot/image`. The drawing shows the sole as seen from
below: the foot's left edge is on the image's right. Details in
[TACTILE_FOOT.md](docs/pace/TACTILE_FOOT.md#see-it-in-foxglove-next-to-the-real-insole).

## 3. Calibrate the insole from a bag

```bash
uv run python scripts/tools/calibrate_footrix.py path/to/flat.mcap \
  --validate path/to/gravel.mcap
```

It prints `NEWTONS_PER_COUNT` (from the robot's weight while it walks) and
`SOLE_PROFILE_MM` (a height per taxel that makes the simulated load map look like
the measured one). Paste them into `src/mjlab/sensor/footrix_calibration.py`. Refit
after remounting the insoles.

What the Dec 14 flat bag gave, and what it means:

- **0.41 N per count.** This is right on average (a replay against physics gave
  0.406). Instant by instant the insoles are only good to about 30%. Standing
  still, their summed force wanders 36 N rms around the robot's weight. In single
  support they read up to 420 N while the robot needs about 330 N, more as the load
  moves to the forefoot.
- **Delay.** The insoles lag the joints by about 40 ms.
- **Per-foot force.** For a per-foot force, each foot's share of the two insoles'
  sum times the body weight matches the physics better than counts times 0.41.
- **Shear.** The x and y (shear) channels are not usable as forces. On the flat
  bag x reads about 40% of the normal load in single support, where the real
  sideways force is about 10%.
- **Side.** The driver's x points to the foot's left. This was checked with the
  ankle roll torque, which must follow the centre of pressure across the foot.
  `footrix_taxel_points(mirror=True)` gives the opposite, for an insole mounted the
  other way.

## 4. Real-to-sim replay

Plays a real walk back in physics so the sim walks the same steps, then reads each
foot's ground reaction force (GRF), centre of pressure (CoP) and FOOTRIX taxel
forces, next to the real insoles'.

```bash
uv run python scripts/demos/real_to_sim_replay.py \
  --bag path/to/testing_flat_0.mcap \
  --out real_to_sim_flat.npz --plot real_to_sim_flat.png
```

It takes about 10 s for a 50 s clip on a CPU and needs no GPU or policy.

### How it works

- **Joints.** Each joint is driven by a PD on the recorded `/joint_states`
  position, with the real robot's gains, the ankles' halved (see "Ankle gains"
  below). The recorded torque is added as feedforward.
- **Pelvis.** The bag has no odometry. Orientation comes from the IMU, with the
  start heading set to zero. Position is rebuilt by pinning the sole of the loaded
  foot (the one the insoles see carrying more) to the floor.
- **Pelvis assist.** A 6-D spring-damper pulls the free-floating pelvis toward
  that pose. The assist force is logged. Without it the replay falls within 1.5 s,
  since it has no balance feedback. On the flat bag it averages 6.0% of the body
  weight, so the feet carry the robot and the GRF comes from the physics.
- **Sim forces.** GRF is the sum of each foot's floor contacts. CoP is the
  force-weighted contact point. The taxel forces use the same model as
  `TactileFootSensor`.
- **Real forces.** Each insole's counts times `NEWTONS_PER_COUNT`, and their
  force-weighted centre.

Frames: forces in newtons. CoP in metres, in the foot sole frame (the
`left_foot` / `right_foot` sites): x to the toes, y to the foot's left, origin at
the middle of the sole. That is also the frame of `footrix_taxel_points()`.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--bag` | (required) | the MCAP |
| `--out` | `real_to_sim.npz` | output file |
| `--plot` | none | PNG of real vs sim Fz and CoP and the assist share |
| `--start-s`, `--duration-s` | the loaded part of the bag | window, in seconds from the bag start |
| `--assist-kp`, `--assist-kd` | 3000, 300 | pelvis position spring (N/m) and damper |
| `--assist-rot-kp`, `--assist-rot-kd` | 300, 30 | pelvis orientation spring and damper |
| `--gain-scale` | 1.0 | scales the real joint PD gains |
| `--ankle-gain-scale` | 0.5 | further scales the ankles' gains; 1.0 keeps the real robot's (below) |
| `--no-effort-feedforward` | | drop the recorded torques |
| `--newtons-per-count` | 0.41 | insole scale |
| `--timestep`, `--log-hz` | 0.002, 100 | physics step and output rate |

The default window starts 1 s after the insoles first carry the robot and ends
1 s before they last do. This leaves out the robot hanging from the gantry and
being lifted.

### What it prints

On the Dec 14 flat bag:

```
replaying 32.8-85.7 s of the bag (26436 steps)
joint tracking rms: legs 1.01 deg, max 2.46 deg (right_ankle_roll_joint)
pelvis assist force: mean 6.0% of weight, 95th pct 11.0%, vertical mean -4 N
sum of foot Fz: sim mean 331 N, real (insoles) 317 N
left  foot: Fz corr 0.72, rms diff 77 N | CoP x corr 0.88, mean |diff| x 11 mm, y 6 mm
right foot: Fz corr 0.83, rms diff 60 N | CoP x corr 0.83, mean |diff| x 18 mm, y 5 mm
```

How to read these lines:

- **Tracking.** Joint tracking under a couple of degrees means the sim walked the
  same motion.
- **Assist.** An assist much above 10% of the weight means the sim could not
  follow there, and its forces should not be trusted. On this bag that happens at
  54-55 s, where the real robot stumbles.
- **Delay.** The correlations do not correct for the insoles' 40 ms delay. Shifted
  by it, Fz correlates 0.86 / 0.93 and CoP x 0.90 / 0.85.
- **Ankle gains.** The ankles' PD gains are half the real robot's by default. The
  recorded torque already holds the real ankle torque, which sets the CoP, and a
  stiff ankle PD that fights the floor moves it. `--ankle-gain-scale 1.0` keeps
  the real gains and prints CoP x 14 / 19 mm and y 7 / 12 mm here, with the same
  Fz. With the insoles' delay removed, the default lowers the mean CoP distance
  from 20 to 17 mm on the first half of the walk, from 17 to 15 mm on the second
  half and from 20 to 16 mm standing, and by 1 to 18 mm on the gravel bag. A
  larger `--gain-scale` tracks the joints closer but makes the CoP worse (whole
  clip: 27 mm at 2 and 47 mm at 4, against 20 mm).

### The output file

| Key | Shape | Content |
| --- | --- | --- |
| `t` | `[T]` | seconds from the bag start |
| `sim_grf` | `[T, 2, 3]` | sim force on each foot from the floor, world frame (left, right) |
| `sim_grf_foot` | `[T, 2, 3]` | the same in the foot sole frame |
| `sim_cop`, `real_cop` | `[T, 2, 2]` | CoP in the foot sole frame, m (NaN when unloaded) |
| `real_fz` | `[T, 2]` | insole normal force, N |
| `sim_taxels`, `real_taxels` | `[T, 2, 154]` | taxel forces, N, in the driver's taxel order |
| `assist` | `[T, 6]` | pelvis assist force and torque, world frame |
| `q_sim`, `q_real`, `joints` | `[T, J]`, `[J]` | joint positions and names |
| `base_pos`, `base_quat` | `[T, 3]`, `[T, 4]` | sim pelvis pose (wxyz) |
| `real_base_pos`, `real_base_quat` | `[T, 3]`, `[T, 4]` | rebuilt real pelvis pose |
| `t0`, `weight` | | bag start time (s), robot weight (N) |

```python
import numpy as np

z = np.load("real_to_sim_flat.npz")
w = float(z["weight"])
valid = np.linalg.norm(z["assist"][:, :3], axis=1) < 0.1 * w  # trust these samples
left_fz_sim, left_fz_real = z["sim_grf"][:, 0, 2], z["real_fz"][:, 0]
left_cop_sim_mm = z["sim_cop"][:, 0] * 1e3
```

### Limits

- **Not ASAP.** This is not ASAP-style real-to-sim. ASAP learns a delta-action
  model so the sim follows the real robot without external help. Here a small,
  logged pelvis assist does that job.
- **Pelvis estimate.** The real pelvis position is an estimate (no odometry or
  motion capture).
- **Rigid foot.** The sim foot is rigid. Touchdown impacts are sharper than the
  insole shows (about 450 N against 350 N). At push-off the CoP reaches further
  toward the toes than the taxels cover.
- **Flat floor by default.** `--gravel-seed N` replays on the rough tactile task's
  gravel heightfield instead (seeded, so `N` picks the stones). The bag does not
  record where the real stones were, so only average taxel maps can be compared.
  The comparison is described in
  [TACTILE_FOOT.md](docs/pace/TACTILE_FOOT.md#rough-ground-and-the-gravel-bag).

### Refit the learned CoP correction

The tactile sensor's optional `cop_correction` learns the gap between the sim and
insole centre of pressure from these output files. After a new bag or a change to
the replay, refit it from the saved replays:

```bash
uv run --with scikit-learn python scripts/tools/fit_footrix_cop_correction.py \
  real_to_sim_flat.npz real_to_sim_gravel_seed0.npz   # any number of clips
```

It writes `src/mjlab/sensor/footrix_cop_correction.npz`. Its numbers and limits are
in [TACTILE_FOOT.md](docs/pace/TACTILE_FOOT.md#learned-centre-of-pressure-correction).
