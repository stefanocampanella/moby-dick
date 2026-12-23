# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests of the points that count in the loss and their weights (mobydick.training.loss_masks)."""

import numpy as np
import pytest

from mobydick.data.stores import get_dataset
from mobydick.geometry.grid import get_grid
from mobydick.training.loss_masks import (
  get_loss_masks,
  get_sea_area,
  get_sea_masks,
  sea_points_outside_the_grid_mask,
)


@pytest.fixture
def sea_masks(training_configs):
  return get_sea_masks(get_sea_area(get_dataset(training_configs.dataset, "all"), [2, 0]))


def test_loss_masks(training_configs, sea_masks, mask_path):
  """A point counts in the loss of a variable where there is sea at its level and the mesh decodes it: land below the
  first level is out of the volume variables only, and a cell partly sea is in. Sea cells whose series is constant
  count: their target is 0."""
  dataset = get_dataset(training_configs.dataset, (2, 0))
  grid = get_grid(mask_path)
  decoded = np.ones_like(grid.mask)
  masks = get_loss_masks(sea_masks, dataset[["thetao", "zos"]], grid, decoded)
  assert masks["thetao"].dims == ("level", "lat", "lon") and masks["zos"].dims == ("lat", "lon")
  np.testing.assert_array_equal(masks["zos"].values, grid.mask)
  assert masks["zos"].isel(lat=1, lon=1)
  assert not masks["thetao"].sel(level=2).isel(lat=0, lon=0) and masks["thetao"].sel(level=0).isel(lat=0, lon=0)
  assert not masks["thetao"].isel(lat=3, lon=4).any()
  decoded[0, 1] = False
  undecoded = get_loss_masks(sea_masks, dataset[["thetao", "zos"]], grid, decoded)
  assert not undecoded["zos"].isel(lat=0, lon=1) and not undecoded["thetao"].isel(lat=0, lon=1).any()
  assert int(undecoded["zos"].sum()) == int(masks["zos"].sum()) - 1
  with pytest.raises(ValueError, match="lat coordinates"):
    get_loss_masks(sea_masks, dataset[["zos"]], grid._replace(lat=grid.lat + 1), decoded)


def test_sea_outside_the_grid_mask_is_counted(sea_masks, mask_path):
  """Training warns about sea points outside the graph store's mask (a store made with another mask): with the mask of
  the data there are none; marking an ocean point as land counts it."""
  grid = get_grid(mask_path)
  assert sea_points_outside_the_grid_mask(sea_masks, grid) == 0
  mask = grid.mask.copy()
  assert mask[0, 0]
  mask[0, 0] = False
  assert sea_points_outside_the_grid_mask(sea_masks, grid._replace(mask=mask)) == 1


def test_sea_area(training_configs):
  """The loss weights are the sea areas of the store, areacello × seafrac (a partly sea cell counts by its share, land
  not at all), scaled to a mean of 1 over the sea surface: the surface ones at the first level, whatever the task's
  levels, the volume ones at the task's levels, with their layer thickness from depth_bnds."""
  dataset = get_dataset(training_configs.dataset, "all")
  area = get_sea_area(dataset, [2, 1])
  areacello = dataset["areacello"].values.astype(np.float64)
  seafrac = dataset["seafrac"].values.astype(np.float64)
  surface = areacello * seafrac[0]
  scale = surface[surface > 0].mean()
  np.testing.assert_allclose(area["surface"].values, surface / scale, rtol=1e-12)
  assert area["surface"].dims == ("lat", "lon") and area["volume"].dims == ("level", "lat", "lon")
  np.testing.assert_array_equal(area["volume"]["level"].values, [2, 1])
  np.testing.assert_allclose(area["volume"].values, areacello * seafrac[[2, 1]] / scale, rtol=1e-12)
  bounds = dataset["depth_bnds"].values[[2, 1]].astype(np.float64)
  np.testing.assert_allclose(area["thickness"].values, bounds[:, 1] - bounds[:, 0], rtol=1e-12)
  # The partly sea cell of the synthetic store (seafrac 0.4 at the surface) and the land column.
  assert area["surface"].isel(lat=1, lon=1) == pytest.approx(0.4 * areacello[1, 1] / scale)
  assert area["surface"].isel(lat=3, lon=4) == 0
  with pytest.raises(ValueError, match="areacello"):
    get_sea_area(dataset.drop_vars("areacello"), [0])
