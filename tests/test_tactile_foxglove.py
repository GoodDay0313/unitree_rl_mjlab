"""Tests for streaming FOOTRIX taxels to Foxglove."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import get_test_device, make_scene_and_sim

from mjlab.sensor import (
  ObjRef,
  TactileFootSensorCfg,
  TaxelPatternCfg,
  footrix_layout,
  footrix_taxel_points,
)

pytest.importorskip("cv2")
pytest.importorskip("foxglove")

from mjlab.viewer.tactile_foxglove import (  # noqa: E402
  TactileFoxglovePublisher,
  render_foot,
  sim_to_driver,
)

# A 0.22 m x 0.08 m plate, a little larger than the FOOTRIX layout, weighing 4 kg.
PLATE_XML = """
  <mujoco>
    <worldbody>
      <geom name="ground" type="plane" size="5 5 0.1"/>
      <body name="foot" pos="0 0 0.012">
        <freejoint name="free_joint"/>
        <geom name="plate" type="box" size="0.11 0.04 0.01" mass="4.0"/>
        <site name="sole" pos="0 0 -0.01"/>
      </body>
    </worldbody>
  </mujoco>
"""


def test_sim_forces_become_driver_counts_and_module_resultants():
  force = np.zeros(footrix_layout.NUM_TAXELS)
  force[0] = 10.0  # heel
  force[47] = 300.0  # midfoot, beyond the 255-count ceiling
  force[-1] = 0.2  # forefoot, rounds to zero counts
  taxels, modules = sim_to_driver(force, newtons_per_count=0.5)
  assert taxels.shape == (154, 3) and modules.shape == (3, 3)
  assert taxels[0, 2] == 20 and taxels[47, 2] == 255 and taxels[-1, 2] == 0
  assert (taxels[:, :2] == 0).all()
  np.testing.assert_allclose(modules[:, 2], [10.0, 300.0, 0.2])
  assert (modules[:, :2] == 0).all()


def test_render_foot_colours_loaded_taxels_where_the_driver_puts_them():
  taxels = np.zeros((footrix_layout.NUM_TAXELS, 3))
  taxels[12, 2] = 100  # the rearmost heel taxel, driver (0, -83) mm
  image = render_foot(taxels, np.zeros((3, 3)), scale=100.0, px_per_mm=4.4)
  assert image.shape == (26 + 985 + 96, 404, 3) and image.dtype == np.uint8
  # Driver (0, -83) mm -> pixel (46 * 4.4, 26 + (132 + 83) * 4.4); dark blue fill.
  x, y = round(46 * 4.4), 26 + round(215 * 4.4)
  assert image[y - 10, x].tolist() == [126, 61, 14]


def test_publisher_streams_both_topics_of_each_foot(tmp_path: Path):
  cfg = TactileFootSensorCfg(
    name="foot_tactile",
    frame=(ObjRef(type="site", name="sole", entity="robot"),),
    contact_bodies=("foot",),
    pattern=TaxelPatternCfg(points=footrix_taxel_points()),
  )
  scene, sim = make_scene_and_sim(get_test_device(), PLATE_XML, (cfg,), num_envs=1)
  for _ in range(200):
    sim.step()
  sim.sense()

  class _Env:
    pass

  env = _Env()
  env.scene = scene  # type: ignore[attr-defined]
  mcap = tmp_path / "tactile.mcap"
  publisher = TactileFoxglovePublisher(env, port=0, rate_hz=1.0, mcap_path=str(mcap))
  assert publisher.names == ("sole",)
  assert publisher.publish(force=True)
  assert not publisher.publish()  # Rate-limited.
  publisher.close()

  content = mcap.read_bytes()
  for topic in ("image", "taxels", "module_forces", "wrench", "taxel_forces"):
    assert f"/sim/sole/{topic}".encode() in content
