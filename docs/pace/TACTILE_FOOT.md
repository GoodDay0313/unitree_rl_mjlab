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

## Where the code is

| File | What is in it |
| --- | --- |
| [`sensor/footrix_layout.py`](../../src/mjlab/sensor/footrix_layout.py) | The PaXini FOOTRIX taxel layout, copied from `locomanip_deploy`'s `paxini_sensor` driver |
| [`sensor/tactile_foot_sensor.py`](../../src/mjlab/sensor/tactile_foot_sensor.py) | The sensor, the taxel layout, and the two distribution functions |
| [`envs/mdp/observations.py`](../../src/mjlab/envs/mdp/observations.py) | `tactile_foot_features`, `tactile_foot_taxels` |
| [`tasks/velocity/config/g1/env_cfgs.py`](../../src/mjlab/tasks/velocity/config/g1/env_cfgs.py) | `unitree_g1_flat_tactile_env_cfg` |
| [`tests/test_tactile_foot_sensor.py`](../../tests/test_tactile_foot_sensor.py) | A loaded plate with a known answer, an edge overhang, and the G1 task |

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

Leaning left loads the left foot more and the left edge of both soles (image left),
forward moves the load toward the toes (image top), back toward the heel.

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
  load the same side. If they are mirrored, use `footrix_taxel_points(mirror=True)`
  in `unitree_g1_flat_tactile_env_cfg`.
- **Scale.** `--foxglove-newtons-per-count` (default 0.5) turns sim newtons into
  counts. Tune it until the colours of a still stand match.
- **Shear.** The sim has none, so its shear lines and readout stay at zero.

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
