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
"""The store training reads (moby-dick make-training-store), from the local copy of the dataset and its climatology.

The fields that vary in time are written as anomalies from the climatology and its trend, or as they are, variable by
variable (`anomalies`); in their units, to be normalized in training (the statistics are in a file of their own). Every
variable is float32 and 0 outside the sea.
"""

import json
import logging
import pathlib
from collections.abc import Callable, Hashable

import dask.array
import numpy as np
import xarray as xr

from mobydick.data import windows, zarr_store
from mobydick.data.calendar import climatology_index
from mobydick.data.climatology import climatology_basis
from mobydick.data.config import ClimatologyConfig, PrecipitationConfig, ToaConfig, TrainingStoreConfig
from mobydick.data.mask import as_bool
from mobydick.data.source import open_store

logger = logging.getLogger(__name__)


def _variable_masks(dataset: xr.Dataset, configs: TrainingStoreConfig) -> dict[Hashable, xr.DataArray]:
  """Boolean mask of each masked variable (read into memory); a mask with depth masks variables without it by level 0."""
  masks = {}
  for mask_name, names in configs.masks.items():
    if mask_name not in dataset:
      raise ValueError(f"Mask {mask_name!r} not in the dataset")
    mask = as_bool(dataset[mask_name])
    for name in names:
      if name not in dataset:
        raise ValueError(f"Variable {name!r} of mask {mask_name!r} not in the dataset")
      if "depth" in mask.dims and "depth" not in dataset[name].dims:
        masks[name] = mask.isel(depth=0, drop=True)
      else:
        masks[name] = mask
  return masks


def _check_finite(values: xr.DataArray, name: Hashable) -> xr.DataArray:
  """Fail, when computed, on values that are not finite: missing data must be outside the variable's mask."""

  def check(block: np.ndarray) -> np.ndarray:
    if not np.isfinite(block).all():
      raise ValueError(f"{name}: non-finite values inside its mask (or without a mask); check the inputs and masks")
    return block

  return xr.apply_ufunc(check, values, dask="parallelized", output_dtypes=[values.dtype])


def _min_max(values: xr.DataArray, inside: xr.DataArray | None) -> xr.DataArray:
  """Min-max normalize a static field over the points inside its mask; integer fields (masks) are only cast."""
  if not np.issubdtype(values.dtype, np.floating):
    return values.astype(np.float32)
  values = values.compute()
  inside_values = values if inside is None else values.where(inside)
  minimum = inside_values.min()
  span = inside_values.max() - minimum
  return ((values - minimum) / span.where(span != 0, 1)).astype(np.float32)


def _toa(time: xr.DataArray, lat: xr.DataArray, lon: xr.DataArray, toa: ToaConfig, time_shard: int) -> xr.DataArray:
  """The TOA incident solar radiation (`windows.toa_incident_solar_radiation`) at each time, lazily, one Dask chunk per
  shard."""
  times = dask.array.from_array(time.values, chunks=time_shard)
  values = times.map_blocks(
    lambda block: windows.toa_incident_solar_radiation(block, lat.values, lon.values, toa),
    new_axis=[1, 2],
    chunks=(times.chunks[0], (lat.size,), (lon.size,)),
    dtype=np.float32,
  )
  return xr.DataArray(
    values,
    dims=("time", "lat", "lon"),
    coords={"time": time, "lat": lat, "lon": lon},
    attrs={
      "long_name": "TOA incident solar radiation over the day after the time, divided by the scale",
      "units": "1",
      "scale": toa.scale,
      "scale_units": "J m-2",
      "comment": f"Sum of the top-of-atmosphere incident solar radiation over [time, time + 1 day), trapezoidal rule "
      f"over {windows.TOA_INTEGRATION_BINS} bins, ERA5's total solar irradiance, divided by {toa.scale:g} J m-2 "
      "(moby-dick make-training-store).",
    },
  )


class _Normals:
  """The climatology of a variable at the times of the dataset, as an array computed when it is sliced: Dask then holds
  the coefficients once, and the normals of one block of days per thread."""

  def __init__(self, shape: tuple[int, ...], days: Callable[[slice], np.ndarray], dtype: type):
    self.shape, self.ndim, self.dtype = shape, len(shape), np.dtype(dtype)
    self._days = days

  def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
    # Blocks are whole along every dimension but time.
    return self._days(key[0])


def _anomalies(values: xr.DataArray, climatology: xr.Dataset) -> xr.DataArray:
  """Values (time first) minus their normals, lazily, in float32.

  The mean of the cell is subtracted first, then the rest of the normal, which is small: the anomalies of a large field
  that hardly varies (deep salinity) keep the precision of the values.
  """
  terms = climatology_basis(climatology, values["time"]).values.astype(np.float32)
  coefficients = climatology[str(values.name)].transpose("coefficient", *values.dims[1:]).values
  rest = _Normals(values.shape, lambda days: np.tensordot(terms[days, 1:], coefficients[1:], axes=1), np.float32)
  rest = dask.array.from_array(rest, chunks=values.chunks, name=False, meta=np.zeros((), np.float32))
  return values.astype(np.float32) - coefficients[0] - rest


def _daily(statistic: xr.DataArray, values: xr.DataArray) -> dask.array.Array:
  """A statistic per day of the year at the times of values, with its chunks along time."""
  index = climatology_index(values["time"])
  statistic_values = statistic.transpose("day", *values.dims[1:]).values
  normals = _Normals(values.shape, lambda days: statistic_values[index[days]], np.float32)
  return dask.array.from_array(normals, chunks=values.chunks, name=False, meta=np.zeros((), np.float32))


def _precipitation(
  values: xr.DataArray, climatology: xr.Dataset, rain: PrecipitationConfig, anomaly: bool
) -> tuple[xr.DataArray, xr.DataArray]:
  """The two features of precipitation (lazily): the logarithm of the amount over the threshold on wet days, 0 on the
  others, and the wet-day indicator; as anomalies, minus their climatology (that of the logarithm on wet days only)."""
  wet = values >= rain.threshold
  amount = xr.ufuncs.log(values.where(wet, rain.threshold) / rain.threshold)
  # Comparisons with NaN are false: missing values must not pass for dry days.
  indicator = xr.where(wet, 1.0, 0.0).where(values.notnull())
  if anomaly:
    amount = (amount - _daily(climatology[f"{rain.variable}_log_mean"], values)).where(wet, 0.0)
    indicator = indicator - _daily(climatology[f"{rain.variable}_wet_probability"], values)
  return amount, indicator


def _precipitation_settings(climatology: xr.Dataset) -> PrecipitationConfig | None:
  """The settings of precipitation the climatology was computed with (the threshold must be the same)."""
  return ClimatologyConfig.model_validate_json(climatology.attrs["settings"]).precipitation


def make_training_store(dataset: xr.Dataset, climatology: xr.Dataset, configs: TrainingStoreConfig) -> xr.Dataset:
  """The training store of the dataset (the local copy), lazily.

  - Variables in `anomalies`: x - normal(t), in their units. The other time-dependent ones: x.
  - Precipitation, if the climatology has its statistics, is two variables: `<name>_wet` and `<name>`, see
    `_precipitation`.
  - The TOA incident solar radiation is added with `toa`.
  - Static variables are min-max normalized, except `unnormalized` ones.
  - Values outside the variable's mask (`masks`) are 0; non-finite values elsewhere are an error.
  """
  snapshots = [data.attrs.get("input_dataset_snapshot") for data in (dataset, climatology)]
  if snapshots[0] != snapshots[1]:
    raise ValueError(f"The dataset and the climatology are of different snapshots: {snapshots[0]} and {snapshots[1]}")
  time_dependent = [str(name) for name, values in dataset.data_vars.items() if "time" in values.dims]
  anomalies = time_dependent if configs.anomalies is None else configs.anomalies
  if unknown := sorted(set(anomalies) - set(time_dependent)):
    raise ValueError(f"Not time-dependent variables of the dataset: {unknown}")
  if not_static := sorted(name for name in configs.unnormalized if name not in dataset or name in time_dependent):
    raise ValueError(f"Not static variables of the dataset: {not_static}")
  rain = _precipitation_settings(climatology)
  rain_name = None if rain is None else rain.variable
  if missing := sorted(name for name in anomalies if name != rain_name and name not in climatology):
    raise ValueError(f"Variables without a climatology: {missing}")
  added = ([f"{rain_name}_wet"] if rain_name in dataset else []) + ([configs.toa.name] if configs.toa else [])
  if taken := sorted(set(added) & set(dataset.variables)):
    raise ValueError(f"Variables to add are already in the dataset: {taken}")
  masks = _variable_masks(dataset, configs)

  result = {}
  for key, values in dataset.data_vars.items():
    name, inside = str(key), masks.get(key)
    if name in configs.unnormalized:
      fields = {name: values.astype(np.float32).chunk({})}
    elif name not in time_dependent:
      # One chunk, as written (in memory after the normalization).
      fields = {name: _min_max(values, inside).chunk({})}
    else:
      values = values.transpose("time", ...).chunk(zarr_store.write_chunks(values.variable, configs))
      if rain is not None and name == rain.variable:
        amount, indicator = _precipitation(values, climatology, rain, anomaly=name in anomalies)
        fields = {name: amount, f"{name}_wet": indicator}
      elif name in anomalies:
        fields = {name: _anomalies(values, climatology)}
      else:
        fields = {name: values}
    for field, data in fields.items():
      if inside is not None:
        data = data.where(inside, 0.0)
      result[field] = _check_finite(data.astype(np.float32), field).assign_attrs(values.attrs)
  if rain is not None and rain.variable in dataset:
    normal = " minus its climatology" if rain.variable in anomalies else ""
    result[rain.variable].attrs = {
      "long_name": f"ln({rain.variable} / {rain.threshold:g}){normal} on wet days, 0 on the others",
      "units": "1",
    }
    result[f"{rain.variable}_wet"].attrs = {
      "long_name": f"1 where {rain.variable} >= {rain.threshold:g}, else 0{normal}",
      "units": "1",
    }
  if configs.toa is not None:
    result[configs.toa.name] = _toa(dataset["time"], dataset["lat"], dataset["lon"], configs.toa, configs.time_shard)

  # The dataset's coordinates, bounds included.
  store = xr.Dataset(result, coords=dataset.coords, attrs=dataset.attrs).drop_encoding()
  store.attrs.update(
    anomalies=anomalies,
    settings=configs.model_dump_json(),
    climatology_settings=climatology.attrs["settings"],
    climatology_epoch=climatology.attrs["epoch"],
    climatology_period=climatology.attrs["period"],
  )
  raw = [name for name in time_dependent if name not in anomalies]
  rules = f"anomalies from the climatology and its trend: {json.dumps(anomalies)}; as they are: {json.dumps(raw)}"
  history = f"{dataset.attrs.get('history', '')}\nTraining store: {rules} (moby-dick make-training-store)."
  store.attrs["history"] = history.strip()
  return store


def write_training_store(
  dataset_path: str, climatology_path: str, output_path: pathlib.Path, configs: TrainingStoreConfig, overwrite: bool
) -> None:
  """Write the training store of the local copy at dataset_path, with the climatology at climatology_path."""
  dataset, climatology = (open_store(path, configs.io_threads) for path in (dataset_path, climatology_path))
  zarr_store.write_store(make_training_store(dataset, climatology, configs), output_path, configs, overwrite)
