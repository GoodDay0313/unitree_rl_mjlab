# Tactile foot sensing on the G1

This page shows how to give the G1 insole-like signals: how hard each foot
presses, how much of the sole touches, and where the load sits. The full
reference is the [tactile foot sensor page](../source/sensors/tactile_foot_sensor.rst).

## What you get

`Mjlab-Velocity-Flat-Tactile-Unitree-G1` is the flat velocity task plus:

- a `TactileFootSensor` named `foot_tactile` with 40 taxels per foot, and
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
