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
"""The model's grid: latitudes, longitudes and the mask of the points that are graph nodes, from the mask written by
moby-dick compute-mask (or a graph store, which stores it)."""

import logging
import os
from typing import NamedTuple

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


class Grid(NamedTuple):
  """The model grid: latitudes, longitudes and the boolean (lat, lon) mask of the grid points that are nodes."""

  lat: np.ndarray
  lon: np.ndarray
  mask: np.ndarray


def check_grid_coordinates(name: str, data: xr.Dataset, grid: Grid) -> None:
  """Fail unless `data` has the latitudes and longitudes of the grid (that of the graph store, in training)."""
  for dim, values in (("lat", grid.lat), ("lon", grid.lon)):
    if not np.array_equal(data[dim].values, values):
      raise ValueError(f"{name} and the grid have different {dim} coordinates")


def get_grid(path: str | os.PathLike) -> Grid:
  """Load the grid from the boolean (lat, lon) mask written by moby-dick compute-mask."""
  logger.info(f"Loading the grid mask from {path}")
  mask = xr.open_dataarray(path, engine="zarr", chunks=None).load()
  if mask.dtype != bool or set(mask.dims) != {"lat", "lon"}:
    raise ValueError(
      f"Expected a boolean (lat, lon) mask in {path}, found {mask.dtype} {mask.dims}: "
      "write it with moby-dick compute-mask"
    )
  return Grid(lat=mask["lat"].to_numpy(), lon=mask["lon"].to_numpy(), mask=mask.transpose("lat", "lon").to_numpy())


def get_grid_source(path: str | os.PathLike) -> dict[str, str]:
  """What the mask at path says of the dataset it was made from (its attributes `input_*`: location and snapshot)."""
  with xr.open_dataarray(path, engine="zarr", chunks=None) as mask:
    return {str(name): value for name, value in mask.attrs.items() if str(name).startswith("input_")}
