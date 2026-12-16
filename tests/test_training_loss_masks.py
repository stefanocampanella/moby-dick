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
"""Tests of the points that count in the loss (mobydick.training.loss_masks)."""

import numpy as np
import pytest

from mobydick.data.stores import get_tendency_std
from mobydick.geometry.grid import get_grid
from mobydick.training.config import SourceConfig
from mobydick.training.loss_masks import get_loss_masks, points_outside_the_grid_mask


def test_loss_masks(training_configs, tendency_std_path, mask_path):
  """Per target variable and level: grid points decoded from the mesh with a non-constant series. A grid point the
  decoder leaves out (too far from the mesh) is predicted from its own input only, so it is out of every variable's
  mask, at every level."""
  configs = training_configs.model_copy(update={"tendency_std": SourceConfig(path=tendency_std_path)})
  tendency_std = get_tendency_std(configs)
  grid = get_grid(mask_path)
  decoded = np.ones_like(grid.mask, dtype=bool)
  masks = get_loss_masks(tendency_std, grid, ["thetao", "zos"], decoded)
  # Volume variables get one mask per level, surface variables a (lat, lon) one.
  assert masks["thetao"].dtype == bool and masks["thetao"].dims == ("level", "lat", "lon")
  assert masks["zos"].dims == ("lat", "lon")
  # Land below the surface of an ocean column is excluded at that level only.
  assert not masks["thetao"].sel(level=2).isel(lat=0, lon=0) and masks["thetao"].sel(level=0).isel(lat=0, lon=0)
  # The land column is outside the grid mask and constant.
  assert not masks["zos"].isel(lat=3, lon=4) and not masks["thetao"].isel(lat=3, lon=4).any()
  assert int(masks["thetao"].sum()) == 2 * 20 - 3
  # A grid point that is not decoded is out of the loss of every variable, at every level.
  assert masks["zos"].isel(lat=0, lon=0) and masks["thetao"].isel(lat=0, lon=0).any()
  decoded[0, 0] = False
  undecoded = get_loss_masks(tendency_std, grid, ["thetao", "zos"], decoded)
  assert not undecoded["zos"].isel(lat=0, lon=0) and not undecoded["thetao"].isel(lat=0, lon=0).any()
  assert int(undecoded["zos"].sum()) == int(masks["zos"].sum()) - 1
  # A target variable without tendency_std, or a grid with other coordinates, is an error.
  with pytest.raises(ValueError, match="so"):
    get_loss_masks(tendency_std, grid, ["thetao", "so"], decoded)
  with pytest.raises(ValueError, match="lat coordinates"):
    get_loss_masks(tendency_std, grid._replace(lat=grid.lat + 1), ["thetao"], decoded)


def test_varying_targets_outside_the_grid_mask_are_counted(training_configs, tendency_std_path, mask_path):
  """Training warns about grid points with varying targets outside the graph file's mask (a file made with another
  mask): with the mask of the data there are none; marking an ocean point as land counts it, once for all targets and
  levels."""
  configs = training_configs.model_copy(update={"tendency_std": SourceConfig(path=tendency_std_path)})
  tendency_std = get_tendency_std(configs)
  grid = get_grid(mask_path)
  assert points_outside_the_grid_mask(tendency_std, grid, ["thetao", "zos"]) == 0
  mask = grid.mask.copy()
  assert mask[0, 0]
  mask[0, 0] = False
  assert points_outside_the_grid_mask(tendency_std, grid._replace(mask=mask), ["thetao", "zos"]) == 1
