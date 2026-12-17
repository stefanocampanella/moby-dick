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
"""The points of each target variable that count in the loss."""

from collections.abc import Iterable

import numpy as np
import xarray as xr

from mobydick.geometry.grid import Grid, check_grid_coordinates


def get_loss_masks(
  tendency_std: xr.Dataset, grid: Grid, target_variables: Iterable[str], decoded: np.ndarray
) -> xr.Dataset:
  """Points of each target variable (and level) that count in the loss: grid nodes that are decoded from the mesh
  (`decoded`, a boolean (lat, lon) array: `ModelGraphs.decoded_grid_mask`) and whose series is not constant.

  Constant points (tendency_std 0) include those outside the masks of the variables (0 in the standardized store),
  e.g. land below the surface of ocean columns. Grid nodes too far from the mesh to be decoded are predicted from their
  own input only: they are left out, and predicted as their input (`mask.Mask`).
  """
  missing = [name for name in target_variables if name not in tendency_std]
  if missing:
    raise ValueError(f"No tendency_std for the target variables {missing}")
  check_grid_coordinates("tendency_std", tendency_std, grid)
  points = np.asarray(grid.mask, dtype=bool) & np.asarray(decoded, dtype=bool)
  grid_mask = xr.DataArray(points, dims=("lat", "lon"), coords={"lat": grid.lat, "lon": grid.lon})
  # For volume variables (thetao, so, ...) `tendency_std[name] > 0` is a (level, lat, lon) array, so each level gets
  # its own mask; `&` broadcasts the 2D grid mask over the levels. Surface variables get (lat, lon) masks.
  return xr.Dataset({name: (tendency_std[name] > 0) & grid_mask for name in target_variables})


def points_outside_the_grid_mask(tendency_std: xr.Dataset, grid: Grid, target_variables: Iterable[str]) -> int:
  """The number of grid points outside the grid mask where a target variable is not constant (tendency_std > 0, at
  any level). Targets are 0 outside their source's mask in the standardized store, so with the mask of the data this
  is 0; otherwise the graphs were made with another mask, and these points are neither predicted nor in the loss."""
  check_grid_coordinates("tendency_std", tendency_std, grid)
  varying = np.zeros(np.shape(grid.mask), dtype=bool)
  for name in target_variables:
    positive = tendency_std[name] > 0
    other_dims = [dim for dim in positive.dims if dim not in ("lat", "lon")]
    varying |= positive.any(other_dims).transpose("lat", "lon").values
  return int((varying & ~np.asarray(grid.mask, dtype=bool)).sum())
