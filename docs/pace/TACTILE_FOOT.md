# Tactile foot sensing on the G1

This page shows how to give the G1 insole-like signals: how hard each foot
presses, how much of the sole touches, and where the load sits. The full
reference is the [tactile foot sensor page](../source/sensors/tactile_foot_sensor.rst).

## What you get

`Mjlab-Velocity-Flat-Tactile-Unitree-G1` is the flat velocity task plus:

- a `TactileFootSensor` named `foot_tactile` with the 154 taxels per foot of the
  PaXini PX-FOOTRIX insole on the real robot, in the hardware driver's order
  (heel 47, midfoot 41, forefoot 66), and
- one observation term, `foot_tactile`, in both the actor and critic groups.

The observation is four numbers per foot, eight in total:

| Number | Meaning | Range |
| --- | --- | --- |
| force | net normal force over body weight | 0 to 1.5 |
| area | fraction of taxels that are loaded | 0 to 1 |
| cop x, cop y | centre of pressure over the sole's half extents | -1 to 1 |

`Mjlab-Velocity-Rough-Tactile-Unitree-G1` is the rough velocity task, with its
height scan, on rigid gravel, plus the same sensor and observation. There the
sensor follows the solver's individual contacts (see
[Rough ground](#rough-ground-and-the-gravel-bag)).

## Where the code is

| File | What is in it |
| --- | --- |
| [`sensor/footrix_layout.py`](../../src/mjlab/sensor/footrix_layout.py) | The PaXini FOOTRIX taxel layout, copied from `locomanip_deploy`'s `paxini_sensor` driver |
| [`sensor/tactile_foot_sensor.py`](../../src/mjlab/sensor/tactile_foot_sensor.py) | The sensor, the taxel layout, and the distribution functions |
| [`sensor/footrix_calibration.py`](../../src/mjlab/sensor/footrix_calibration.py) | Newtons per count, the sole profile and the gravel midfoot correction |
| [`envs/mdp/observations.py`](../../src/mjlab/envs/mdp/observations.py) | `tactile_foot_features`, `tactile_foot_taxels` |
| [`tasks/velocity/config/g1/env_cfgs.py`](../../src/mjlab/tasks/velocity/config/g1/env_cfgs.py) | `unitree_g1_flat_tactile_env_cfg`, `unitree_g1_rough_tactile_env_cfg`, `GravelSurfaceCfg`, `footrix_sensor_cfg` |
| [`scripts/demos/real_to_sim_replay.py`](../../scripts/demos/real_to_sim_replay.py) | A real walk replayed in physics, on flat ground or the gravel |
| [`tests/test_tactile_foot_sensor.py`](../../tests/test_tactile_foot_sensor.py) | A loaded plate with a known answer, an edge overhang, raised pads, contact kernels, and both G1 tasks |

## How the taxel forces are made

The simulator gives one resultant per foot: a net force and the point it acts
through. The sensor spreads that over the taxels in three steps.

1. Cast one ray per taxel out of the sole. A taxel close to the surface and facing
   it gets a large weight; a taxel hanging over an edge gets none.
2. Split the foot's net normal force by those weights, then blend each taxel with
   its neighbours a little, as a soft sole would.
3. Slide the load across the touching taxels until its centre of pressure matches
   the foot's own.

Step 3 is needed because a flat rigid foot on flat ground has the same gap under
every taxel. Without it the load would look centred even while the robot leans on
its toes. Steps 1 and 2 follow the TactileStep paper (arXiv 2609.28959).

## Try it

```bash
# The sensor against known answers, then the G1 task (the last test is slow).
uv run pytest tests/test_tactile_foot_sensor.py

# Look at it with zero actions.
uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero --num-envs 4

# Two-iteration training smoke run.
uv run train Mjlab-Velocity-Flat-Tactile-Unitree-G1 \
  --env.scene.num-envs 64 --agent.max-iterations 2
```

The actor input is 8 numbers larger than the plain flat task, so its checkpoints
do not load here.

## See it in Foxglove, next to the real insole

`play --foxglove True` draws the simulated taxels exactly like the real PaXini
driver's visualizer and streams them to Foxglove. No ROS is needed on this side.

```bash
uv sync --extra foxglove
uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero --foxglove True
# or a trained policy:
uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --checkpoint-file <model.pt> \
  --foxglove True --foxglove-mcap sim_tactile.mcap
```

In Foxglove, open a connection to `ws://127.0.0.1:8766` (use `127.0.0.1`; the
server does not listen on `localhost`'s IPv6 address). Then open the layout menu at
the top right, choose **Import from file…** and pick
[`scripts/demos/tactile_tilt_foxglove.json`](../../scripts/demos/tactile_tilt_foxglove.json).
It shows `/sim/left_foot/image` and `/sim/right_foot/image` side by side, with the
tilt demo's `/sim/phase` below them (empty under `play`). Foxglove keeps the
imported layout in your account, so this is needed only once.

To check the directions by eye without a trained policy, run the tilt demo. It
holds the robot by the pelvis and leans it flat, left, right, forward and back for
3 s each, on the same port and topics:

```bash
uv run python scripts/demos/tactile_tilt.py
```

Leaning left loads the left foot more and the left edge of both soles. The driver's
image shows the sole as seen from below, so the foot's left edge is on the image's
right. Forward moves the load toward the toes (image top), back toward the heel.

The real sensor, from `locomanip_deploy`:

```bash
pixi run ros2 launch paxini_sensor paxini_launch.py \
  sensors:=left_foot:/dev/serial/by-id/<left>,right_foot:/dev/serial/by-id/<right>
pixi run tool_foxglove   # foxglove_bridge on ws://localhost:8765
```

Open that in a second Foxglove window and put `/left_foot/image` beside
`/sim/left_foot/image`. Both sides publish `taxels`, `module_forces`, `wrench` and
`image` with the same fields, so a plot of `/sim/left_foot/taxels.data[14]` matches
`/left_foot/taxels.data[14]` (taxel 4's Fz). The sim also publishes
`taxel_forces`, the unrounded taxel forces in newtons.

Things to check with the real insole:

- **Side.** Lean the robot (or press the insole) toward its left. Both images should
  load the same side. On the Dec 14 flat bag the ankle roll torque puts driver x
  on the foot's left (see `footrix_layout.py`); if a remounted insole disagrees,
  use `footrix_taxel_points(mirror=True)` in `unitree_g1_flat_tactile_env_cfg`.
- **Scale.** `--foxglove-newtons-per-count` (default 0.41, measured; see below)
  turns sim newtons into counts.
- **Shear.** The sim has none, so its shear lines and readout stay at zero.

## Calibration against the real insole

`mjlab/sensor/footrix_calibration.py` holds two numbers fitted on a rosbag of the
G1 with both insoles walking on flat ground (Dec 14 2026), and the
`Mjlab-Velocity-Flat-Tactile-Unitree-G1` task uses them.

- **`NEWTONS_PER_COUNT = 0.41`.** While the robot walks its mean vertical
  acceleration is zero, so the summed counts of both insoles carry its weight
  (33.4 kg). The ratio is not a sensor constant: one foot alone gave 0.39 to 0.44
  on flat ground and 0.26 to 0.44 on gravel, and the summed counts swing about
  30% within a step while the body hardly accelerates. Read taxel forces as good
  to about 30%.
- **`SOLE_PROFILE`**, a height per taxel added to its ray-cast gap
  (`TactileFootSensorCfg.sole_profile`). On a flat floor every gap is equal, so
  without it the load spreads over the whole sole. The real insole loads the heel
  and forefoot centres and hardly the rim or the midfoot module. The heights are
  effective: the G1 sole is flat to within 2 mm under the taxels, so they describe
  where the insole takes load on flat ground, not the sole's shape. Fitted on the
  flat bag and scored on frames left out of the fit:

  | | contact area | peak taxel | distance to the real distribution (half L1) |
  |---|---|---|---|
  | real insole | 0.26 | 15 N | 0 |
  | flat sole (before) | 0.53 | 6 N | 0.58 |
  | fitted profile | 0.31 | 13 N | 0.17 |

  In the G1 simulation itself, held in the real robot's measured standing pose
  with both feet carrying its weight, the contact area went from 0.84/0.72 (left
  /right) to 0.40/0.36 and the peak taxel from 3/4 N to 9/10 N. The rest of the
  gap to the real 0.22 and 15 N is where the load sits: the solver puts the
  centre of pressure 25 mm behind the foot centre, the real robot stands 55 mm
  behind it.

The profile is fitted on flat ground. On gravel the insoles load the midfoot
module far more, which the ray-cast gaps alone do not reproduce in simulation
(see [Rough ground](#rough-ground-and-the-gravel-bag)).

To recalibrate after remounting the insoles, record a bag with
`paxini_sensor`, `/imu_broadcaster/imu`, `/joint_states`,
`/lower_body_controller/cmd_vel` and `/robot_description` while the robot stands
and walks on flat ground, then:

```bash
uv sync --extra foxglove
uv run python scripts/tools/calibrate_footrix.py flat_0.mcap --validate gravel_0.mcap
```

It finds which `paxini_<n>` is the left foot (their order follows the USB
adapters), prints both numbers and scores the profile. Paste them into
`footrix_calibration.py`.

## Rough ground and the gravel bag

On flat ground the ray gaps are equal and the sole profile decides which taxels
load. On gravel a foot rests on a few stones, and one resultant cannot tell one
stone under the middle from two at the ends. The rough task's sensor therefore
uses `model="per_contact"`: each of the foot's strongest solver contacts (up to
16) spreads its share of the net force around itself, through the same ray and
profile weights. This only happens where the rays see relief about the sole's best
plane, so flat ground and smooth slopes give exactly the flat task's taxels. The
neighbour blend widens from 0.3 to 0.4 with the relief and does not cross a step.
The [sensor reference](../source/sensors/tactile_foot_sensor.rst) has the details.

The gravel (`GravelSurfaceCfg`) is a rigid heightfield on a 10 mm grid with stones
of 0 to 12 mm drawn every 25 mm. The task lays 16 m by 16 m of it with flat ground
around, and the replay uses the same surface for its rays and contacts.

### What the real insoles show on gravel

The Dec 14 gravel bag has no record of where the stones were, so the sim can only
be compared with the insoles on average. While walking (nonzero `cmd_vel`), the
real insoles put about 35% of the load on the midfoot module, against 7% when
walking on the flat bag. Why is not known. The G1 sole is flat, so it is not an
arch that stones fill; larger or moving real stones, the rubber sole and insole
giving under point loads, and the taxels responding differently on gravel are all
possible. The simulated foot is flat and rigid, so on rigid gravel it rests on the
highest stones, and its solver contacts put only 11 to 24% of the load near the
midfoot, depending on the terrain seed. On top of that the flat-ground profile
counts the midfoot about 8 mm high, which leaves it about 6% of the load.
`GRAVEL_MIDFOOT_OFFSETS` takes those 8 mm off inside the contact kernels only, so
contacts near the midfoot can load it. It is an empirical correction of the
average map, not a model of the cause.

### Results

Each row runs the same recorded rays, contacts, net forces and centres of
pressure through one model. The samples are feet that both the insoles and the
sim load above 50 N while walking and while the pelvis assist is under 10% of the
weight: 1000 to 1182 per seed, at a mean assist of 7.4%. Distance is the half L1
distance between the mean taxel maps (0 equal, 1 disjoint). The replay runs with
its default, softer ankles (see `GUIDE.md` section 4).

| Walking, seeds 0 to 3 | distance | held out | heel/mid/toe % | area | peak taxel |
| --- | --- | --- | --- | --- | --- |
| real insoles | 0 | 0 | 30/37/33 | 0.48 to 0.50 | 26 N |
| resultant (flat task's model) | 0.36 to 0.40 | 0.40 | 40/6/54 | 0.38 to 0.39 | 32 to 35 N |
| per contact, fixed blend | 0.32 to 0.36 | 0.35 | 39/9/52 | 0.43 | 26 to 27 N |
| per contact, adaptive blend | 0.32 to 0.36 | 0.35 | 39/9/52 | 0.43 to 0.44 | 24 to 25 N |
| per contact, adaptive, midfoot (task) | 0.21 to 0.23 | 0.23 | 29/28/43 | 0.46 to 0.48 | 22 to 23 N |

- **Held out.** The kernel width (32 mm), the prior exponent (0.7) and the 8 mm
  midfoot offset were chosen on the first half of the walk with terrain seeds 0 and 1.
  The 0.4 blend matched the first half's area and peak. "held out" is the second
  half with seeds 2 and 3. These settings were chosen on the replay's earlier,
  stiffer ankles (`--ankle-gain-scale 1.0`), where the held-out distances were
  0.39, 0.35, 0.35 and 0.22. They were not the lowest first-half distance then
  either (a 40 mm kernel was 0.01 lower) but matched the insoles' area and peak.
  The current replay gives the same picture (the 8 mm offset is 0.003 and the 32
  mm kernel 0.012 above the best first-half distance, which comes with a 0.40 area
  and a 31 N peak against the insoles' 0.49 and 25 N), so they were kept.
- **Contacts alone** move the map 0.04 closer and the peak taxel from 32 to 35 N
  down to 26 to 27 N (real 26 N), but keep the load off the midfoot.
- **The adaptive blend** barely moves the map. It trades peak force for contact
  area: from no blend to 0.7, the area goes from 0.42 to 0.49 and the peak from 29
  to 19 N.
- **Most of the gain is the midfoot offset.** The resultant model with the same
  kind of offset on its own ray weights (6 mm, chosen the same way) reaches 0.25
  held out, but keeps a 31 N peak taxel and 0.43 area. The contact kernels add
  0.02, bring the area to the insoles' and the peak to 22 to 23 N, a little under
  their 26 N.
- **The correction needs the region.** Capping the profile of every taxel inside
  the kernels instead (at 2 to 14 mm, chosen the same way) reaches only 0.35 held
  out, like contacts alone. Without the midfoot offset, the best kernel settings on
  the first half reach 0.35.
- **What the policy sees.** The eight observed numbers are the net force, the
  contact area and the centre of pressure. Every model keeps the force and matches
  the same centre of pressure, so of the eight only the area changes (and the
  resultant model's centre of pressure on the few samples it misses), from 0.38
  to 0.39 for the resultant model to 0.46 to 0.48 (insoles 0.48 to 0.50). The full map
  matters for `tactile_foot_taxels`, Foxglove and sim-to-real comparisons.
- **Invariants.** In every model the taxels sum to the net force within 3e-13 N.
  The per-contact models put the centre of pressure on the contact centroid within
  0.01 mm. The resultant model misses it by more than 5 mm on 0.1 to 3% of the
  samples, so its mean residual reaches 2.3 and 4.8 mm on two seeds.

Standing on gravel is not a usable reference. With a zero command the insoles
carry only 51% of the robot's weight (the sim's feet 98%), their heel module reads
0 to 5% of it, and their centre of pressure sits 10 to 19 mm ahead of the sim's.
All models are 0.59 to 0.78 from that map.

The per-contact model costs about 7% more per step than the resultant one (80
against 75 ms at 1024 environments on a laptop RTX 5070 Ti). The gravel takes about
30 s to build. 4096 environments of the rough tasks, with or without taxels, do not
fit in that GPU's 12 GB.

### Reproduce

```bash
uv sync --extra foxglove  # mcap readers
BAG=path/to/gravel_last_policy_episode/test1_last_policy_episode_0.mcap
for seed in 0 1 2 3; do
  uv run python scripts/demos/real_to_sim_replay.py --bag "$BAG" \
    --gravel-seed "$seed" --out "logs/footrix_rough/gravel_seed$seed.npz"
done

# The sensor, then both G1 tasks (slow).
uv run pytest tests/test_tactile_foot_sensor.py

# Look at it, and a short training run.
uv run play Mjlab-Velocity-Rough-Tactile-Unitree-G1 --agent zero --num-envs 4
uv run train Mjlab-Velocity-Rough-Tactile-Unitree-G1 \
  --env.scene.num-envs 64 --agent.max-iterations 3 --agent.logger tensorboard
```

Each replay takes about 25 s on a CPU and prints the table above for its seed,
split into walking and standing and into the two halves of the walk. The npz
holds every model's taxels (`resultant_taxels`, `contact_taxels`,
`contact_adaptive_taxels`, and `sim_taxels` for the task's model), the ray gaps and
the contact slots.

### What this does not show

- **Where stones were.** A closer average map says the model loads the right
  regions on this gravel. A recording with measured stone positions is needed
  to check single steps.
- **Why the midfoot loads.** The offset matches the average map without a cause.
  Measuring the real stones, or loading each insole module with known weights on
  gravel, would separate the candidates above.
- **Other gravel and other insoles.** The midfoot offset and the kernel settings come
  from one 46 s walk with one insole mounting. The held-out half shares both.
- **Moving stones and soft ground.** The gravel is rigid and fixed, and the replay
  pushes the pelvis (11 to 12% of the weight on average over the gravel clip, 6%
  on the flat one).
- **Shear.** As on flat ground, only the normal force is distributed.

## Learned centre-of-pressure correction

Even with the replay's tuned ankles, the solver's centre of pressure sits about
16 mm from the insoles' on flat ground and 19 mm on gravel. Contact physics did not
close that gap. Softer foot contact gained about 1 mm on the flat bag and nothing on
gravel, and the right setting depends on the floor. The correction is learned
instead. `TactileFootSensorCfg.cop_correction` adds an offset to the solver's
centre of pressure before step 5 tilts the taxels to it.

The offset comes from gradient-boosted trees, one ensemble per foot and axis, with
12 inputs per foot:
- the solver's centre of pressure x and y;
- the normal force over the weight;
- the change of those three over 20, 60 and 100 ms.

Those lags are one, three and five steps of the 50 Hz G1 tasks. The sensor keeps
the history at each `sim.sense()`, so the lags must be whole policy steps.

```python
footrix_sensor_cfg(per_contact=False, cop_correction=True)  # in env_cfgs.py
```

Mean distance from the insoles' centre of pressure, in mm, on time held out from
the fit. Rows are feet that the insole and the sim both load above 50 N, with the
pelvis assist under 10% of the weight.

| | flat, test (64 to 86 s) | flat, 5-fold CV | gravel, seeds 2 and 3, last 40% |
| --- | ---: | ---: | ---: |
| none | 15.6 | 16.0 | 19.3 |
| no history | 11.6 | 12.5 | 13.9 |
| 20/50/100 ms (the study's lags) | 11.6 | 10.6 | 13.0 |
| **20/60/100 ms (shipped)** | **11.6** | **10.5** | **13.0** |
| 20/40/100 ms | 11.9 | 10.5 | 13.0 |

The gravel column trains on the flat walk plus the first 60% of the gravel walk on
seeds 0 and 1. Mixing in gravel rows did not hurt the flat test (11.1 to 12.0 mm
across mixes). The shipped model is fitted on the whole flat walk and all four
gravel replays. The trees run in torch and agree with scikit-learn to 1e-5 mm. At
1024 environments the step time did not change measurably.

Not shown:
- **Other gaits.** The bags were walked by another controller. On flat ground,
  holding out the 11 s of steady walking made a flat-only correction worse than
  none. Under random actions the offsets average 28 mm, against 12 to 25 mm on the
  replays. No trained walking policy has been checked yet.
- **Insole delay and noise.** The target is the insoles' centre of pressure moved
  back by their 40 ms delay, so the corrected sim is not delayed. The tactile
  observations add neither delay nor noise.

```bash
uv run --with scikit-learn python scripts/tools/fit_footrix_cop_correction.py \
  logs/footrix_rough/flat_final.npz logs/footrix_rough/gravel_seed{0,1,2,3}.npz
```

## Add it to your own task

Follow the [new-environment tutorial](NEW_ENVIRONMENT_TUTORIAL.md) and copy
`unitree_g1_flat_tactile_env_cfg`: append the sensor to `cfg.scene.sensors`, then
add the observation term to the groups that should see it. To feed every taxel to
the policy, use `tactile_foot_taxels` instead of `tactile_foot_features`.

## What it cannot tell you

- Whether the ground is soft. The force is redistributed, not computed from
  deformation.
- Contact outside the taxel layout. The centre of pressure can only move as far as
  the outermost taxels.
- Shear. Only the force along the sole normal is distributed.
