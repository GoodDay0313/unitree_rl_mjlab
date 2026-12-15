"""Taxel layout of the PaXini PX-FOOTRIX sole sensor (PXSR-STDSL04A).

This is the sensor on the real robot. ``MODULES`` is copied unchanged from the
hardware driver (``locomanip_deploy/src/hardware/paxini_sensor/paxini_sensor/
footrix_layout.py``), so taxel ``i`` here is taxel ``i`` of the driver's
``<sensor_name>/taxels`` topic: the heel, midfoot and forefoot modules
concatenated in module order, each in the order of its taxel registers.

``MODULES[m] = (region name, [(x_mm, y_mm), ...])``. In the driver's frame, x runs
across the foot and y along it toward the toes, in millimetres. Both insoles use
the same, unmirrored layout, as in the vendor app.

:func:`footrix_taxel_points` maps the layout into a foot frame whose x points to
the toes, y to the left and z up, which is how the G1 ``left_foot`` and
``right_foot`` sites are oriented:

- foot x = driver y, shifted so the middle of the layout's length sits on the
  frame origin;
- foot y = driver x, i.e. driver x points to the foot's left when the sole is
  seen from above, on both insoles.

The driver does not document the sign of its x, and the layout is close to
mirror-symmetric across the foot, so the sign only decides which side each index
lands on. It was measured on the flat-ground rosbag of the real G1 (Dec 14 2026):
the ankle roll motor holds the moment of the sole load about the ankle, so its
torque must follow minus the centre of pressure across the foot times the load.
With driver x to the foot's left, the insoles give a correlation of -0.82 (left)
and -0.58 (right) with that torque, as the simulated foot does; with the opposite
sign they give +0.82 and +0.58. Along the foot the insoles agree with the ankle
pitch torque (+0.91, +0.87). ``mirror=True`` gives the opposite sign.
"""

from __future__ import annotations

MODULES: list[tuple[str, list[tuple[float, float]]]] = [
  (
    "heel",
    [
      (29.21, -57.06), (28.67, -14.5), (19.12, -14.5), (9.56, -14.49),
      (0.01, -14.49), (0.0, -60.16), (9.74, -59.13), (19.47, -58.1),
      (-29.11, -57.0), (-26.02, -67.13), (-19.44, -75.39), (-10.35, -80.84),
      (0.0, -83.0), (0.0, -71.58), (-9.7, -59.11), (-19.41, -58.05),
      (-17.64, -67.2), (-8.91, -69.97), (-28.64, -14.48), (-19.09, -14.49),
      (-9.54, -14.49), (10.37, -80.86), (19.47, -75.46), (26.05, -67.16),
      (17.67, -67.25), (8.93, -69.99), (29.39, -46.43), (29.15, -35.79),
      (28.91, -25.14), (0.01, -25.91), (0.01, -37.33), (0.0, -48.74),
      (9.67, -36.83), (19.38, -36.32), (9.59, -25.68), (19.23, -25.42),
      (9.71, -47.98), (19.49, -47.2), (-28.84, -25.12), (-29.0, -35.76),
      (-29.41, -46.38), (-9.62, -36.82), (-19.31, -36.3), (-9.69, -47.96),
      (-19.46, -47.17), (-9.56, -25.67), (-19.17, -25.4),
    ],
  ),
  (
    "midfoot",
    [
      (-17.53, 24.48), (-18.6, 33.83), (-27.92, 33.75), (-26.41, 24.32),
      (-9.27, 33.91), (-8.73, 24.48), (0.06, 33.99), (0.01, 24.18),
      (9.39, 34.07), (8.84, 24.27), (18.72, 34.15), (17.68, 24.4),
      (28.04, 34.23), (26.58, 24.44), (19.51, -5.17), (29.24, -5.04),
      (30.63, 5.16), (20.22, 5.52), (-29.13, -5.69), (-19.41, -5.63),
      (-20.95, 4.85), (-30.47, 4.31), (-32.39, 14.21), (-23.97, 14.5),
      (-9.68, -5.56), (-10.68, 5.56), (0.06, -5.5), (0.01, 4.83),
      (9.79, -5.42), (9.82, 4.78), (37.37, 34.31), (35.79, 24.6),
      (-15.98, 15.01), (16.85, 14.96), (24.78, 15.03), (32.68, 15.03),
      (8.72, 14.45), (0.01, 14.5), (-8.06, 14.99), (-35.47, 23.82),
      (-37.25, 33.67),
    ],
  ),
  (
    "forefoot",
    [
      (-27.93, 43.5), (-18.62, 43.5), (0.01, 43.5), (-9.3, 43.5),
      (27.95, 43.5), (18.64, 43.5), (37.26, 43.5), (-37.24, 43.5),
      (9.32, 43.5), (16.75, 98.01), (26.37, 87.27), (0.03, 101.25),
      (-8.42, 100.21), (-9.4, 111.39), (0.03, 112.8), (-18.58, 54.82),
      (-27.92, 54.74), (19.11, 107.65), (28.14, 109.14), (32.64, 98.94),
      (24.73, 97.56), (17.49, 87.63), (0.02, 89.7), (-8.61, 88.79),
      (-8.98, 77.57), (0.02, 78.15), (8.61, 100.09), (8.71, 88.78),
      (-9.18, 66.26), (0.02, 66.6), (-9.26, 54.92), (0.01, 55.05),
      (-18.94, 107.77), (-24.52, 97.81), (-16.5, 98.28), (-26.28, 87.49),
      (-17.38, 87.82), (-27.29, 76.87), (-18.08, 77.1), (-27.78, 65.87),
      (-18.45, 66.02), (27.3, 76.62), (18.1, 76.85), (27.75, 65.75),
      (18.43, 65.92), (27.91, 54.67), (18.57, 54.74), (37.3, 54.67),
      (37.12, 65.84), (36.56, 77.0), (35.2, 88.08), (-37.32, 54.7),
      (20.86, 117.54), (11.05, 122.73), (9.55, 111.36), (0.03, 124.35),
      (-10.97, 122.71), (-20.81, 117.56), (-28.06, 109.14), (-32.59, 98.95),
      (-35.22, 88.11), (-36.6, 77.02), (-37.21, 65.87), (9.01, 77.49),
      (9.19, 66.25), (9.27, 54.88),
    ],
  ),
]  # fmt: skip

MODULE_NAMES: tuple[str, ...] = tuple(name for name, _ in MODULES)
"""Region of each module, in module order: heel, midfoot, forefoot."""

COUNTS: tuple[int, ...] = tuple(len(points) for _, points in MODULES)
"""Taxels per module, in module order (47, 41, 66)."""

NUM_TAXELS: int = sum(COUNTS)
"""Taxels per insole (154)."""

MODULE_SLICES: tuple[slice, ...] = tuple(
  slice(sum(COUNTS[:m]), sum(COUNTS[: m + 1])) for m in range(len(COUNTS))
)
"""Index range of each module in the concatenated taxel vector."""

_ALL_MM = [point for _, points in MODULES for point in points]
LENGTH_CENTER_MM: float = 0.5 * (
  min(y for _, y in _ALL_MM) + max(y for _, y in _ALL_MM)
)
"""Driver y of the middle of the layout's length, put on the foot frame origin."""


def footrix_taxel_points(
  mirror: bool = False,
  offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[tuple[float, float], ...]:
  """FOOTRIX taxel positions in a foot frame (x to the toes, y left), in metres.

  The order is the driver's taxel order (heel, midfoot, forefoot modules).

  Args:
    mirror: Take driver x as pointing to the foot's right instead of its left.
    offset: Extra (x, y) shift of the whole layout in the foot frame, in metres.

  Returns:
    One ``(x, y)`` per taxel, ``NUM_TAXELS`` in all.
  """
  side = -1.0 if mirror else 1.0
  return tuple(
    (
      (y_mm - LENGTH_CENTER_MM) * 1e-3 + offset[0],
      side * x_mm * 1e-3 + offset[1],
    )
    for x_mm, y_mm in _ALL_MM
  )
