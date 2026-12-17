# SPDX-FileCopyrightText: 2025 Stefano Campanella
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

import numpy as np
import xarray as xr

from mobydick.data.download import climatology_index


def get_climatology_ref(climatology: xr.Dataset, targets_sample: xr.Dataset, time_dim: str = "time") -> xr.Dataset:
  """The climatology of each target time, on the target times and levels: the bin of its day in a 365-day climatology
  with time bins 0, ..., 364 (as published; February 29 takes February 28's, `climatology_index`). The targets need
  absolute times."""
  variables = list(targets_sample.keys())
  climatology_chunk = climatology[variables]
  if "level" in targets_sample.dims:
    climatology_chunk = climatology_chunk.sel(level=targets_sample.level)
  bins = climatology_index(targets_sample[time_dim])
  return climatology_chunk.isel({time_dim: bins}).assign_coords({time_dim: targets_sample[time_dim]})


def spatial_average(
  dataset: xr.Dataset,
  area: xr.DataArray,
  skipna: bool,
  preserved_dims: list[str] | None = None,
) -> xr.Dataset:
  """Mean over every dimension but `preserved_dims` (default batch and time), each point weighted by its sea area
  (`area`, e.g. areacello × seafrac, over (lat, lon) or (level, lat, lon); 0 outside the sea)."""
  preserved_dims = preserved_dims or ["batch", "time"]
  return dataset.weighted(area.fillna(0.0)).mean(
    [dim for dim in dataset.dims if dim not in preserved_dims], skipna=skipna
  )


def get_acc(
  forecast: xr.Dataset,
  truth: xr.Dataset,
  climatology_ref: xr.Dataset,
  area: xr.DataArray,
  skipna: bool = False,
) -> xr.Dataset:
  forecast_anom = forecast - climatology_ref
  truth_anom = truth - climatology_ref
  norm_sq = spatial_average(forecast_anom**2, area, skipna=skipna) * spatial_average(truth_anom**2, area, skipna=skipna)
  norm = xr.apply_ufunc(np.sqrt, norm_sq)
  return spatial_average(forecast_anom * truth_anom, area, skipna=skipna) / norm


def get_rmse(
  forecast: xr.Dataset,
  truth: xr.Dataset,
  area: xr.DataArray,
  skipna: bool = False,
) -> xr.Dataset:
  mse = spatial_average((forecast - truth) ** 2, area, skipna=skipna)
  return xr.apply_ufunc(np.sqrt, mse)


def get_nrmse(
  forecast: xr.Dataset,
  truth: xr.Dataset,
  climatology_ref: xr.Dataset,
  area: xr.DataArray,
  skipna: bool = False,
) -> xr.Dataset:
  norm = get_rmse(climatology_ref, truth, area, skipna=skipna)
  return get_rmse(forecast, truth, area, skipna=skipna) / norm


def get_bias(
  forecast: xr.Dataset,
  truth: xr.Dataset,
  area: xr.DataArray,
  skipna: bool = False,
) -> xr.Dataset:
  return spatial_average(forecast - truth, area, skipna=skipna)
