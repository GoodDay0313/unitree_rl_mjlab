.. _tactile_foot_sensor:

Tactile Foot Sensor
===================

``TactileFootSensor`` fills a set of taxels on each sole with normal forces. A
rigid-body simulator does not resolve a pressure field under a foot. It gives one
resultant per foot: a net force and the point it acts through. The sensor spreads
that resultant over the taxels, so the taxel forces always sum to the foot's net
normal force.

It is a force-conserving sensor model, not a pressure simulation. Use it to give a
policy insole-like signals (how hard, how much of the sole, where) and to see which
part of a sole hangs over an edge.


Quick start
-----------

.. code-block:: python

    from mjlab.sensor import (
        ContactMatch, ObjRef, TactileFootSensorCfg, TaxelPatternCfg,
    )

    feet = ("left", "right")
    tactile_cfg = TactileFootSensorCfg(
        name="foot_tactile",
        # One frame per foot: its XY plane is the sole, its -Z points out of it.
        frame=tuple(
            ObjRef(type="site", name=f"{s}_foot", entity="robot") for s in feet
        ),
        # The body whose contacts make up each foot's resultant, in frame order.
        contact_bodies=tuple(f"{s}_ankle_roll_link" for s in feet),
        contact_secondary=ContactMatch(mode="body", pattern="terrain"),
        pattern=TaxelPatternCfg(size=(0.18, 0.06), resolution=0.02),
        include_geom_groups=(0,),
    )

    scene_cfg = SceneCfg(
        entities={"robot": robot_cfg},
        sensors=(tactile_cfg,),
    )

    # Access at runtime. F = feet, N = taxels per foot.
    data = env.scene["foot_tactile"].data
    data.taxel_force     # [B, F, N] newtons, sums to normal_force
    data.taxel_gap       # [B, F, N] metres to the surface, inf if nothing is hit
    data.normal_force    # [B, F]
    data.cop_b           # [B, F, 2] centre of pressure in the foot frame
    data.contact_area    # [B, F] fraction of taxels above contact_threshold
    data.taxel_pos_b     # [N, 2] taxel positions in the foot frame

The sensor is a :ref:`RayCastSensor <raycast_sensor>`, so every raycast field
(``distances``, ``hit_pos_w``, ``normals_w``, frame poses) is available too, and
``debug_vis=True`` draws the taxel rays.


How the force is distributed
----------------------------

Each step, for each foot:

1. **Resultant.** A native contact sensor with ``reduce="netforce"`` gives the net
   contact force and its point of action. The sensor creates one per foot; you do
   not add it yourself. The normal force is the net force along the sole normal.
2. **Rays.** One ray per taxel leaves along the sole normal and returns the gap to
   the surface under that taxel and the surface normal there. Rays start
   ``TaxelPatternCfg.inset`` inside the foot so a touching taxel still hits.
3. **Weights.** A taxel's weight is its facing term (sole normal against surface
   normal) to the power ``normal_power``, times ``exp(-gap / gap_decay)``. The
   weights are normalized to the normal force. ``sole_profile``, if set, adds a
   fixed height per taxel to its gap, for a sole that is not flat.
4. **Compliance.** Each taxel is blended with the mean of its ``num_neighbors``
   nearest taxels by ``diffusion``, then rescaled so the total is unchanged.
5. **Centre of pressure.** With ``model="resultant_wrench"`` or ``"per_contact"``
   the distribution is tilted so its centre of pressure equals the foot's own.
   Each taxel is scaled by ``exp(tilt . xy)``; the two tilt numbers come from
   ``newton_iterations`` Newton steps. Forces stay nonnegative and unsupported
   taxels stay at zero. With ``cop_correction`` the target is the solver's centre
   of pressure plus a learned offset (see below).

Steps 1 to 4 follow TactileStep (`arXiv 2609.28959
<https://arxiv.org/abs/2609.28959>`_). The paper does not state its decay length,
neighbour count or blend factor, so the defaults here are ours.

Choosing a model
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Model
     - What it matches
     - When to use it
   * - ``"resultant_wrench"`` (default)
     - Net normal force and centre of pressure
     - Whenever where the load sits matters
   * - ``"resultant_raycast"``
     - Net normal force only
     - To reproduce the TactileStep distribution
   * - ``"per_contact"``
     - Net normal force, centre of pressure and the solver's contact points
     - On uneven ground, where one resultant hides several separate supports

Step 5 matters because on a rigid flat sole every gap is equal. The gap weights
then say which taxels can carry load, but nothing about where the load sits, and
the plain model spreads a flat contact evenly whatever the weight shift. In
``tests/test_tactile_foot_sensor.py`` a plate loaded 4 cm ahead of its centre reads
a centre of pressure of 4 cm with the default model and about 0 with the plain one.

Learned centre-of-pressure correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A rigid simulated foot and a real insole do not put the centre of pressure in the
same place. ``cop_correction`` names a file of gradient-boosted regression trees
(:mod:`mjlab.sensor.cop_correction`) that predict, per foot, the real minus the
simulated centre of pressure from the solver's centre of pressure, the normal
force over the robot's weight, and their change over a few lags. Step 5 then
tilts to the corrected point, and ``data.cop_correction_b`` holds the offset.

The sensor keeps the history itself. It samples it at each ``sim.sense()``,
once per environment step, and an environment reset fills it with the current
values. The file's lags must therefore be whole environment steps; the sensor
raises otherwise. Below the model's fitted minimum force (50 N for the FOOTRIX
model) the offset fades out, reaching zero at ``cop_correction_fade`` of it.

``mjlab.sensor.footrix_calibration.COP_CORRECTION`` is the model for the FOOTRIX
insoles on the G1, with lags of one, three and five 50 Hz policy steps.
``scripts/tools/fit_footrix_cop_correction.py`` fits a new one from saved
real-to-sim replays.

Uneven ground
^^^^^^^^^^^^^

A foot on gravel rests on a few stones, and a resultant with its centre of pressure
looks the same whether the load sits on one stone in the middle or on two at the
ends. ``model="per_contact"`` also reads up to ``contact_slots`` of the foot's
strongest solver contacts and changes steps 3 and 4:

- Each contact gets a kernel: the ray weights of step 3 times a Gaussian of width
  ``contact_sigma`` around the contact, raised to ``contact_prior_power`` and
  normalized. The kernels are summed with each contact's share of the contact
  load and scaled to the net normal force, which stays the budget when the slots
  hold fewer contacts than the solver made.
- The relief under the foot is the RMS of the ray gaps about their best plane, so
  a tilted foot or a smooth slope has none. Across ``relief_range`` the kernels
  replace the step 3 weights and the blend moves from ``diffusion`` to
  ``rough_diffusion``. On flat ground the model gives exactly the
  ``"resultant_wrench"`` taxels.
- The blend skips neighbours more than three ``gap_decay`` above or below a
  taxel, or without a ray hit, so load does not leak down a step.
- ``contact_height_offsets`` changes ``sole_profile`` inside the kernels only.

The G1 FOOTRIX settings, and how they compare with real insoles on gravel, are in
``docs/pace/TACTILE_FOOT.md``.


Taxel layout
------------

``TaxelPatternCfg`` places taxels in the frame's XY plane, either on a rectangular
grid (``size``, ``resolution``, ``offset``) or at explicit ``points``:

.. code-block:: python

    # 10 x 4 grid.
    TaxelPatternCfg(size=(0.18, 0.06), resolution=0.02)

    # Explicit layout, e.g. sampled from a real insole.
    TaxelPatternCfg(points=((0.08, 0.0), (0.0, 0.02), (0.0, -0.02), (-0.08, 0.0)))

Put the frame on the sole plane. If the frame sits above the sole, the constant
offset cancels in the weights, but ``taxel_gap`` then includes it.

PaXini FOOTRIX insole
^^^^^^^^^^^^^^^^^^^^^

``mjlab.sensor.footrix_layout`` holds the layout of the PaXini PX-FOOTRIX insole
used on the real G1, copied from the hardware driver
(``locomanip_deploy/src/hardware/paxini_sensor``). Its 154 taxels keep the driver's
order: the heel (47), midfoot (41) and forefoot (66) modules concatenated, each in
register order. ``MODULE_SLICES`` gives each module's index range.

.. code-block:: python

    from mjlab.sensor import TaxelPatternCfg, footrix_taxel_points

    TaxelPatternCfg(points=footrix_taxel_points())

``footrix_taxel_points`` maps the driver's millimetre coordinates (x across the
foot, y toward the toes) to a foot frame with x to the toes and y to the left: foot
x is driver y, centred on the middle of the layout's length, and foot y is driver
x. The driver does not state which way its x points. It was measured on a rosbag of
the real G1: the centre of pressure across each insole only follows the ankle roll
torque, as it must, with driver x to the foot's left. ``mirror=True`` flips it.
Both feet use the same, unmirrored layout, as on the hardware. Simulated taxel
forces are in newtons, while the driver publishes raw counts.

``mjlab.sensor.footrix_calibration`` holds what was measured on the real G1:
``NEWTONS_PER_COUNT`` (0.41 N per raw count, from the robot's weight while it walks;
good to about 30%) and ``SOLE_PROFILE``, a height per taxel for ``sole_profile``.
On flat ground every ray-cast gap is equal, so a flat sole spreads the load over
every taxel; the fitted profile gives the rim and the midfoot module larger
effective heights, so the load sits on the heel and forefoot centres, as on the
real insole. The G1 sole itself is flat; the heights describe where the insole
takes load, not the sole's shape.

.. code-block:: python

    from mjlab.sensor.footrix_calibration import SOLE_PROFILE

    TactileFootSensorCfg(
      ...,
      pattern=TaxelPatternCfg(points=footrix_taxel_points()),
      sole_profile=SOLE_PROFILE,
    )

``scripts/tools/calibrate_footrix.py`` refits both from a rosbag of the robot.

Foxglove
^^^^^^^^

``play --foxglove True`` streams the first environment's FOOTRIX taxels to Foxglove,
so the simulated and real insoles can be compared side by side. It publishes, for
each foot site (``left_foot``, ``right_foot``), the topics of the real driver under
``/sim/<foot>/``:

.. list-table::
   :header-rows: 1

   * - Topic
     - Content
   * - ``taxels``
     - ``(154, 3)`` in raw counts: sim force over ``--foxglove-newtons-per-count``
       (default 0.5), rounded and clipped to 0..255. Fx and Fy are zero.
   * - ``module_forces``
     - ``(3, 3)`` heel, midfoot and forefoot resultants in newtons.
   * - ``wrench``
     - Their sum in newtons.
   * - ``taxel_forces``
     - Sim only: ``(154,)`` taxel forces in newtons.
   * - ``image``
     - The driver's foot drawing, taxel ``i`` at driver position ``i``.

The JSON messages keep the ROS field names, so ``/sim/left_foot/taxels.data[14]``
and ``/paxini_0/taxels.data[14]`` are the same Fz. No ROS is needed:

.. code-block:: bash

    uv sync --extra foxglove
    uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero --foxglove True
    # Foxglove: open connection ws://127.0.0.1:8766, then layout menu >
    # Import from file... > scripts/demos/tactile_tilt_foxglove.json


Observations
------------

Two observation terms read the sensor:

.. code-block:: python

    from mjlab.envs import mdp
    from mjlab.managers.observation_manager import ObservationTermCfg

    # Four numbers per foot: force over body weight, contact-area ratio, and the
    # centre of pressure normalized by the layout's half extents.
    ObservationTermCfg(
        func=mdp.tactile_foot_features, params={"sensor_name": "foot_tactile"},
    )

    # Every taxel force over body weight: F * N numbers.
    ObservationTermCfg(
        func=mdp.tactile_foot_taxels, params={"sensor_name": "foot_tactile"},
    )

``tactile_foot_features`` is the compressed form TactileStep gives its policy.
Prefer it: compressed features are what has transferred to hardware.

The ``Mjlab-Velocity-Flat-Tactile-Unitree-G1`` task adds the sensor and the
compressed features to the flat G1 velocity task:

.. code-block:: bash

    uv run train Mjlab-Velocity-Flat-Tactile-Unitree-G1 --env.scene.num-envs 4096
    uv run play Mjlab-Velocity-Flat-Tactile-Unitree-G1 --agent zero

The actor input grows by 8, so checkpoints from the plain flat task do not load.

``Mjlab-Velocity-Rough-Tactile-Unitree-G1`` is the rough G1 task, with its height
scan, on a 12 mm rigid gravel heightfield and with the same eight features from the
``"per_contact"`` model.


Limits
------

- **The centre of pressure comes from the simulator.** On hardware the equivalent
  is an ankle force-torque estimate or the insole itself.
- **Rigid contact only.** The force is redistributed, not computed from
  deformation, so the taxel pattern cannot tell a soft surface from a stiff one.
  With ``"per_contact"`` the load follows the solver's contacts on a rigid foot,
  which cannot wrap around a stone.
- **Coverage.** If the foot touches at a point outside the taxel layout, no
  distribution over the taxels can put the centre of pressure there. The tilt is
  capped by ``tilt_limit`` and leans as far as the cap allows.
- **One surface normal per foot.** The normal force is the net force along the sole
  normal. Shear is not distributed.
