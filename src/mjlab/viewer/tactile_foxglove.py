"""Stream simulated FOOTRIX taxels to Foxglove, the way the real driver shows them.

The real PaXini driver (``locomanip_deploy/src/hardware/paxini_sensor``) publishes
``<name>/taxels``, ``<name>/module_forces``, ``<name>/wrench`` and, from its
visualizer, ``<name>/image``. This module publishes the same four topics from a
:class:`~mjlab.sensor.TactileFootSensor` with the FOOTRIX layout, under
``/sim/<foot>/...``, over a Foxglove WebSocket server. No ROS is needed. The JSON
messages keep the field names of the ROS messages, so a Foxglove panel built on
``/paxini_0/taxels.data[12]`` works on ``/sim/left_foot/taxels.data[12]``.

Units follow the hardware topics:

- ``taxels``: ``(154, 3)`` in raw counts, like the driver. The sim force of each
  taxel is divided by ``newtons_per_count``, rounded and clipped to 0..255. The
  default is the 0.41 N per count measured on the G1
  (``mjlab.sensor.footrix_calibration``).
  The simulator distributes normal force only, so Fx and Fy are zero.
- ``module_forces``: ``(3, 3)`` heel, midfoot and forefoot resultants in newtons.
- ``wrench``: their sum, in newtons.
- ``taxel_forces``: sim only, ``(154,)`` taxel normal forces in newtons, unrounded.
- ``image``: :func:`render_foot`, a copy of the driver's foot drawing. Taxel ``i``
  is drawn at driver position ``i``, so the sim and real images line up index for
  index whatever ``footrix_taxel_points(mirror=...)`` was used.

Needs the ``foxglove`` extra: ``uv sync --extra foxglove``.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import foxglove
import numpy as np
from foxglove.channels import RawImageChannel
from foxglove.messages import RawImage, Timestamp

from mjlab.sensor import TactileFootSensor, footrix_calibration, footrix_layout

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Drawing constants, copied from the driver's paxini_visualizer.py so the two
# images look the same. Colours are BGR.
SURFACE = (255, 255, 255)
EMPTY = (239, 239, 239)
INK = (25, 25, 25)
INK2 = (102, 102, 102)
RAMP = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")

LOADED_COUNTS = 2
SHEAR_MIN_COUNTS = 3
SHEAR_MM_PER_COUNT = 0.4
COP_MIN_COUNTS = 30

FOOT_X_MM = (-46.0, 46.0)
FOOT_Y_MM = (-92.0, 132.0)
TAXEL_RADIUS_MM = 3.7
COP_RADIUS_MM = 5.0
TITLE_PX = 26
READOUT_PX = 96

DEFAULT_PORT = 8766
"""One above foxglove_bridge's 8765, so both can run on the same machine."""


def color_lut(scale: float) -> np.ndarray:
  """BGR colour for every count 0..255: grey when unloaded, then the blue ramp."""
  stops = np.array(
    [[int(h[i : i + 2], 16) for i in (5, 3, 1)] for h in RAMP], dtype=float
  )
  x = np.clip(np.arange(256) / scale, 0.0, 1.0) * (len(RAMP) - 1)
  lut = np.stack(
    [np.interp(x, np.arange(len(RAMP)), stops[:, c]) for c in range(3)], axis=1
  )
  lut[:LOADED_COUNTS] = EMPTY
  return lut.astype(np.uint8)


def _centered_text(image, text, cx, cy, scale, color, halo) -> None:
  (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
  origin = (cx - w // 2, cy + h // 2)
  cv2.putText(image, text, origin, FONT, scale, halo, 6, cv2.LINE_AA)
  cv2.putText(image, text, origin, FONT, scale, color, 1, cv2.LINE_AA)


def render_foot(
  taxels: np.ndarray,
  module_forces: np.ndarray | None,
  scale: float = 100.0,
  px_per_mm: float = 4.4,
  title: str = "",
) -> np.ndarray:
  """Draw a FOOTRIX insole as the driver's visualizer does.

  Args:
    taxels: ``(154, 3)`` (Fx, Fy, Fz) per taxel in raw counts, driver order.
    module_forces: ``(3, 3)`` module resultants in newtons, or ``None``.
    scale: Count at the top of the colour scale.
    px_per_mm: Image scale.
    title: Text in the top-left corner.

  Returns:
    BGR ``uint8`` image, toes up.
  """
  points = np.array([p for _, region in footrix_layout.MODULES for p in region])
  width = int((FOOT_X_MM[1] - FOOT_X_MM[0]) * px_per_mm)
  foot_height = int((FOOT_Y_MM[1] - FOOT_Y_MM[0]) * px_per_mm)
  image = np.full((TITLE_PX + foot_height + READOUT_PX, width, 3), SURFACE, np.uint8)

  def to_px(x_mm: float, y_mm: float) -> tuple[int, int]:
    return (
      int(round((x_mm - FOOT_X_MM[0]) * px_per_mm)),
      TITLE_PX + int(round((FOOT_Y_MM[1] - y_mm) * px_per_mm)),
    )

  cv2.putText(image, title, (8, TITLE_PX - 8), FONT, 0.5, INK2, 1, cv2.LINE_AA)

  fill = color_lut(scale)[np.clip(taxels[:, 2], 0, 255).astype(int)]
  luminance = fill @ np.array([0.114, 0.587, 0.299])
  ink = [SURFACE if lum < 140 else INK for lum in luminance]
  radius = int(round(TAXEL_RADIUS_MM * px_per_mm))
  for (x_mm, y_mm), color in zip(points, fill, strict=True):
    cv2.circle(image, to_px(x_mm, y_mm), radius, color.tolist(), -1, cv2.LINE_AA)
  for (x_mm, y_mm), (sx, sy, _) in zip(points, taxels, strict=True):
    if abs(sx) + abs(sy) >= SHEAR_MIN_COUNTS:
      tip = to_px(x_mm + sx * SHEAR_MM_PER_COUNT, y_mm + sy * SHEAR_MM_PER_COUNT)
      cv2.line(image, to_px(x_mm, y_mm), tip, INK, 2, cv2.LINE_AA)
  for (x_mm, y_mm), fz, color, text_color in zip(
    points, taxels[:, 2], fill, ink, strict=True
  ):
    if fz >= LOADED_COUNTS:
      _centered_text(
        image, f"{fz:.0f}", *to_px(x_mm, y_mm), 0.38, text_color, color.tolist()
      )

  total = taxels[:, 2].sum()
  if total > COP_MIN_COUNTS:
    cop = to_px(*(taxels[:, 2] @ points / total))
    cop_radius = int(round(COP_RADIUS_MM * px_per_mm))
    cv2.circle(image, cop, cop_radius, SURFACE, 6, cv2.LINE_AA)
    cv2.circle(image, cop, cop_radius, INK, 2, cv2.LINE_AA)

  y = TITLE_PX + foot_height + 16
  if module_forces is not None and len(module_forces) == len(footrix_layout.MODULES):
    fx, fy, fz = module_forces.sum(axis=0)
    regions = "   ".join(
      f"{name.capitalize()} {force:.0f}"
      for name, force in zip(
        footrix_layout.MODULE_NAMES, module_forces[:, 2], strict=True
      )
    )
    for line in (
      f"Normal {fz:.0f} N",
      f"Shear across {fx:.0f} N, along {fy:.0f} N",
      f"{regions} N",
    ):
      cv2.putText(image, line, (8, y), FONT, 0.45, INK, 1, cv2.LINE_AA)
      y += 20
  else:
    y += 60
  bar_x, bar_w = 28, 160
  ramp = color_lut(255.0)[LOADED_COUNTS:].reshape(1, -1, 3)
  bar = cv2.resize(ramp, (bar_w, 10), interpolation=cv2.INTER_LINEAR)
  image[y - 8 : y + 2, bar_x : bar_x + bar_w] = bar
  cv2.putText(image, "0", (8, y + 2), FONT, 0.4, INK2, 1, cv2.LINE_AA)
  cv2.putText(
    image,
    f"{scale:.0f}+ counts",
    (bar_x + bar_w + 8, y + 2),
    FONT,
    0.4,
    INK2,
    1,
    cv2.LINE_AA,
  )
  return image


def sim_to_driver(
  taxel_force: np.ndarray, newtons_per_count: float
) -> tuple[np.ndarray, np.ndarray]:
  """One foot's sim taxel forces as the driver would report them.

  Args:
    taxel_force: ``(154,)`` taxel normal forces in newtons, driver order.
    newtons_per_count: Newtons per raw taxel count.

  Returns:
    ``(154, 3)`` taxels in raw counts and ``(3, 3)`` module resultants in newtons.
  """
  taxels = np.zeros((len(taxel_force), 3))
  taxels[:, 2] = np.clip(np.rint(taxel_force / newtons_per_count), 0, 255)
  modules = np.zeros((len(footrix_layout.MODULE_SLICES), 3))
  for m, s in enumerate(footrix_layout.MODULE_SLICES):
    modules[m, 2] = taxel_force[s].sum()
  return taxels, modules


def _multi_array(values: np.ndarray, row_label: str) -> dict[str, Any]:
  """A std_msgs/Float64MultiArray as JSON."""
  rows, cols = values.shape
  return {
    "layout": {
      "dim": [
        {"label": row_label, "size": rows, "stride": rows * cols},
        {"label": "xyz", "size": cols, "stride": cols},
      ],
      "data_offset": 0,
    },
    "data": values.ravel().tolist(),
  }


def _stamp(now_ns: int) -> dict[str, int]:
  return {"sec": now_ns // 1_000_000_000, "nanosec": now_ns % 1_000_000_000}


class TactileFoxglovePublisher:
  """Publishes one environment's FOOTRIX taxels to Foxglove.

  Call :meth:`publish` after every ``env.step``; it rate-limits itself.
  """

  def __init__(
    self,
    env: Any,
    sensor_name: str = "foot_tactile",
    env_index: int = 0,
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    rate_hz: float = 30.0,
    scale: float = 100.0,
    newtons_per_count: float = footrix_calibration.NEWTONS_PER_COUNT,
    mcap_path: str | None = None,
    topic_prefix: str = "/sim",
  ) -> None:
    """Start the server and create the channels.

    Args:
      env: The environment, or a wrapper with ``unwrapped``.
      sensor_name: Name of a TactileFootSensor with the FOOTRIX layout.
      env_index: Environment to show.
      port: WebSocket port.
      host: Interface to listen on.
      rate_hz: Publish rate in wall-clock time.
      scale: Count at the top of the image colour scale (the driver's 100).
      newtons_per_count: Newtons per raw taxel count.
      mcap_path: Also record everything to this MCAP file.
      topic_prefix: Prefix of every topic. ``""`` gives the real driver's names
        (``/left_foot/image``), so a Foxglove layout made for the robot works as is.
    """
    scene = getattr(env, "unwrapped", env).scene
    sensor = scene[sensor_name]
    if not isinstance(sensor, TactileFootSensor):
      raise TypeError(f"'{sensor_name}' is not a TactileFootSensor.")
    if sensor.num_taxels != footrix_layout.NUM_TAXELS:
      raise ValueError(
        f"'{sensor_name}' has {sensor.num_taxels} taxels per foot, not the "
        f"{footrix_layout.NUM_TAXELS} of the FOOTRIX layout."
      )
    frames = sensor.cfg.frame
    frames = frames if isinstance(frames, tuple) else (frames,)
    self.names = tuple(frame.name for frame in frames)
    self.topic_prefix = topic_prefix
    self._sensor = sensor
    self._env_index = env_index
    self._period_ns = int(1e9 / rate_hz)
    self._next_ns = 0
    self._scale = scale
    self._newtons_per_count = newtons_per_count
    self._taxel_label = (
      "taxels(" + "+".join(str(c) for c in footrix_layout.COUNTS) + ")"
    )

    self._mcap = foxglove.open_mcap(mcap_path) if mcap_path else None
    self.server = foxglove.start_server(name="mjlab tactile", host=host, port=port)
    self._channels = [
      {
        "image": RawImageChannel(f"{topic_prefix}/{name}/image"),
        "taxels": foxglove.Channel(f"{topic_prefix}/{name}/taxels"),
        "module_forces": foxglove.Channel(f"{topic_prefix}/{name}/module_forces"),
        "wrench": foxglove.Channel(f"{topic_prefix}/{name}/wrench"),
        "taxel_forces": foxglove.Channel(f"{topic_prefix}/{name}/taxel_forces"),
      }
      for name in self.names
    ]

  def publish(self, force: bool = False) -> bool:
    """Publish the current sensor reading if the rate allows. True if published."""
    now_ns = time.time_ns()
    if not force and now_ns < self._next_ns:
      return False
    self._next_ns = now_ns + self._period_ns
    forces = self._sensor.data.taxel_force[self._env_index].detach().cpu().numpy()
    stamp = _stamp(now_ns)
    for name, channels, foot in zip(self.names, self._channels, forces, strict=True):
      taxels, modules = sim_to_driver(foot.astype(np.float64), self._newtons_per_count)
      total = modules.sum(axis=0)
      channels["taxels"].log(_multi_array(taxels, self._taxel_label))
      channels["module_forces"].log(_multi_array(modules, "modules"))
      channels["taxel_forces"].log({"data": foot.astype(np.float64).tolist()})
      channels["wrench"].log(
        {
          "header": {"stamp": stamp, "frame_id": name},
          "wrench": {
            "force": {"x": total[0], "y": total[1], "z": total[2]},
            "torque": {"x": 0.0, "y": 0.0, "z": 0.0},
          },
        }
      )
      image_channel = channels["image"]
      if image_channel.has_sinks():
        image = render_foot(taxels, modules, self._scale, title=f"sim {name}")
        image_channel.log(
          RawImage(
            timestamp=Timestamp(sec=stamp["sec"], nsec=stamp["nanosec"]),
            frame_id=name,
            width=image.shape[1],
            height=image.shape[0],
            encoding="bgr8",
            step=image.shape[1] * 3,
            data=image.tobytes(),
          )
        )
    return True

  def close(self) -> None:
    self.server.stop()
    if self._mcap is not None:
      self._mcap.close()
      self._mcap = None


class FoxgloveEnvWrapper:
  """Forwards everything to ``env`` and publishes taxels after each ``step``.

  Wrapping the environment rather than the policy keeps publishing alive when the
  viewer swaps checkpoints.
  """

  def __init__(self, env: Any, publisher: TactileFoxglovePublisher) -> None:
    self._env = env
    self._publisher = publisher
    self.num_envs: int = env.num_envs

  @property
  def device(self) -> Any:
    return self._env.device

  @property
  def cfg(self) -> Any:
    return self._env.cfg

  @property
  def unwrapped(self) -> Any:
    return self._env.unwrapped

  def get_observations(self) -> Any:
    return self._env.get_observations()

  def step(self, actions: Any) -> tuple[Any, ...]:
    result = self._env.step(actions)
    self._publisher.publish()
    return result

  def reset(self) -> Any:
    result = self._env.reset()
    self._publisher.publish(force=True)
    return result

  def close(self) -> None:
    self._publisher.close()
    self._env.close()

  def __getattr__(self, name: str) -> Any:
    return getattr(self._env, name)
