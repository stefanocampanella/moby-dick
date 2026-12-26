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
"""The points of each target variable that count in the loss, and their weights (sea areas)."""

from collections.abc import Iterable

import numpy as np
import xarray as xr

from mobydick.geometry.grid import Grid, check_grid_coordinates


def get_sea_masks(sea_area: xr.Dataset) -> xr.Dataset:
  """The points of the sea, as booleans: `surface` for variables without levels, `volume` for the others, from
  `get_sea_area`. Without its `thickness` coordinate, which the predictions would take from their mask: fed back as inputs,
  they would differ from those of the first step."""
  return (sea_area > 0).drop_vars("thickness", errors="ignore")


def get_loss_masks(sea_masks: xr.Dataset, targets: xr.Dataset, grid: Grid, decoded: np.ndarray) -> xr.Dataset:
  """Points of each variable of `targets` (and level) that count in the loss: the sea at that level, on the grid nodes
  that are decoded from the mesh (`decoded`, a boolean (lat, lon) array: `ModelGraphs.decoded_grid_mask`).

  Land below the surface of ocean columns is left out. Grid nodes too far from the mesh to be decoded are predicted from
  their own input only: they are left out, and predicted as their input (`mask.Mask`).
  """
  check_grid_coordinates("the training store", sea_masks, grid)
  points = np.asarray(grid.mask, dtype=bool) & np.asarray(decoded, dtype=bool)
  grid_mask = xr.DataArray(points, dims=("lat", "lon"), coords={"lat": grid.lat, "lon": grid.lon})
  return xr.Dataset(
    {name: sea_masks["volume" if "level" in values.dims else "surface"] & grid_mask for name, values in targets.items()}
  )


def sea_points_outside_the_grid_mask(sea_masks: xr.Dataset, grid: Grid) -> int:
  """The number of sea points outside the grid mask. With the mask of the data this is 0; otherwise the graphs were made
  with another mask, and these points are neither predicted nor in the loss."""
  check_grid_coordinates("the training store", sea_masks, grid)
  surface = sea_masks["surface"].transpose("lat", "lon").values
  return int((surface & ~np.asarray(grid.mask, dtype=bool)).sum())


def get_sea_area(dataset: xr.Dataset, levels: Iterable[int]) -> xr.Dataset:
  """Sea area of each grid cell, the weight of its point in the loss within a level: `areacello × seafrac` of the
  store (written as they are by moby-dick make-training-store), scaled to a mean of 1 over the sea surface (only ratios matter).

  `dataset` is the store opened with all its levels (`level` = depth positions). The result has `surface`, (lat, lon)
  at the first level, for the variables without levels, and `volume`, (level, lat, lon) at `levels`, with the layer
  thickness (from `depth_bnds`) as the coordinate `thickness` along level (for thickness level weights).
  """
  missing = [name for name in ("areacello", "seafrac", "depth_bnds") if name not in dataset.variables]
  if missing:
    raise ValueError(
      f"The store has no {missing}: the loss weights need the cell geometry of moby-dick make-training-store"
    )
  levels = list(levels)
  areacello = dataset["areacello"].astype(np.float64).load()
  seafrac = dataset["seafrac"].astype(np.float64).isel(level=[0, *levels]).load()
  bounds = dataset["depth_bnds"].sel(level=levels).astype(np.float64).load()
  surface = areacello * seafrac.isel(level=0, drop=True)
  scale = float(surface.where(surface > 0).mean())
  volume = (
    (areacello * seafrac.isel(level=slice(1, None)))
    .transpose("level", "lat", "lon")
    .assign_coords(thickness=bounds.isel({bounds.dims[-1]: 1}) - bounds.isel({bounds.dims[-1]: 0}))
  )
  result = xr.Dataset({"surface": surface / scale, "volume": volume / scale})
  return result.drop_vars([name for name in result.coords if name not in ("lat", "lon", "level", "thickness")])
