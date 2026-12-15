"""Calibration of the simulated PaXini FOOTRIX insoles against the real G1.

Fitted with ``scripts/tools/calibrate_footrix.py`` on a rosbag of the G1 with both
insoles standing and walking on flat ground (``testing_flat``, 94 s, Dec 14 2026),
and checked on a walk over gravel recorded the same day.

``NEWTONS_PER_COUNT`` converts the driver's raw taxel counts to newtons. While the
robot walks its mean vertical acceleration is zero, so the summed counts of both
insoles carry its weight (33.4 kg from the bag's URDF): 0.41 N per count. The ratio
is not a constant of the sensor. Single support gave 0.43 (left) and 0.39 (right)
on flat ground and 0.26 and 0.44 on gravel, and the summed counts swing about
+-30% within a step while the body's vertical acceleration barely moves. Treat
taxel-derived forces as good to roughly 30%.

``SOLE_PROFILE`` is a height per taxel, in metres, for
``TactileFootSensorCfg.sole_profile``. On a flat floor every ray-cast gap is equal,
so without it the simulated load spreads over the whole sole: on the flat bag the
sensor's distribution, tilted to the measured centre of pressure, put load on 53%
of the taxels with a 6 N peak, where the insoles showed 26% and 15 N. With the
profile the simulation gives 31% and 13 N, and the share each taxel takes is
three times closer to the measurement (half L1 distance 0.58 to 0.17, on frames
left out of the fit). The rim and the arch come out raised by up to 14 mm and the
heel and forefoot centres low, as a compliant insole on a rounded sole would. On
gravel stones press into the arch, which no fixed profile can predict; the
ray-cast gaps of rough terrain do that part in simulation.

Both feet share one profile (they use the same, unmirrored layout) fitted for the
default ``gap_decay`` of 2 mm. Rerun the script on a new bag after remounting the
insoles.
"""

from __future__ import annotations

from mjlab.sensor import footrix_layout

NEWTONS_PER_COUNT = 0.41
"""Newtons per raw FOOTRIX taxel count, from the robot's weight while walking."""

SOLE_PROFILE_MM: tuple[float, ...] = (
  # heel, taxels 0-46
  8.3, 8.6, 5.0, 2.9, 2.3, 3.0, 4.0, 6.4, 8.2, 12.8,
  13.6, 11.4, 11.7, 6.2, 3.8, 5.3, 9.5, 6.7, 8.7, 4.2,
  2.9, 11.1, 13.2, 12.5, 8.9, 6.5, 8.3, 6.5, 6.6, 0.0,
  0.1, 1.3, 0.9, 3.0, 0.8, 2.9, 2.0, 3.5, 5.8, 6.0,
  6.6, 0.5, 2.1, 1.5, 3.0, 0.6, 2.0,
  # midfoot, taxels 47-87
  6.3, 6.2, 9.4, 7.7, 6.3, 5.0, 6.8, 6.1, 6.6, 6.1,
  7.1, 6.2, 9.0, 7.4, 8.8, 11.4, 10.6, 6.8, 12.4, 10.1,
  8.9, 12.1, 11.9, 8.5, 6.4, 6.4, 5.4, 4.1, 6.2, 5.6,
  13.3, 10.9, 6.8, 7.0, 8.3, 11.4, 6.4, 5.6, 7.0, 11.6,
  12.9,
  # forefoot, taxels 88-153
  5.3, 4.9, 3.6, 2.7, 9.4, 6.1, 11.4, 8.7, 4.5, 6.7,
  6.4, 5.5, 5.6, 8.2, 8.0, 1.1, 2.6, 8.9, 12.7, 13.2,
  8.0, 4.5, 3.7, 3.4, 1.3, 1.5, 5.8, 3.6, 0.0, 0.4,
  0.6, 0.3, 8.6, 7.7, 6.4, 5.4, 3.8, 5.2, 1.7, 3.1,
  0.6, 6.1, 3.9, 5.5, 2.6, 5.6, 2.5, 10.2, 10.5, 10.8,
  11.1, 8.3, 13.0, 12.1, 7.8, 13.7, 13.3, 13.2, 12.8, 11.5,
  11.1, 7.9, 7.4, 1.4, 0.9, 1.8,
)  # fmt: skip
"""Fitted taxel heights in millimetres, in driver order."""

SOLE_PROFILE: tuple[float, ...] = tuple(h * 1e-3 for h in SOLE_PROFILE_MM)
"""``SOLE_PROFILE_MM`` in metres, for ``TactileFootSensorCfg.sole_profile``."""

assert len(SOLE_PROFILE) == footrix_layout.NUM_TAXELS
