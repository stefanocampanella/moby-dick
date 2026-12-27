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
"""The normalization of the training store (moby-dick compute-scales), per variable and level as in GraphCast.

For every variable that varies in time, at each level: the mean and standard deviation of its values, which normalize the
inputs of the model, and the root mean square of its daily changes, which normalizes the changes it predicts. Averages are
over the sea, where the grid nodes of the model are, weighted by sea area, and over the days the climatology was fitted
on, so that no later day enters the normalization. The mean of anomalies is 0; that of raw fields is not.
"""

import concurrent.futures
import logging
import pathlib

import numpy as np
import xarray as xr

from mobydick.data.config import ScalesConfig
from mobydick.data.source import open_store

logger = logging.getLogger(__name__)

STATISTICS = ("mean", "std", "diff_std")
# Days read at a time of one level.
_BLOCK = 256


def level_statistics(series: xr.DataArray, weights: np.ndarray) -> tuple[float, float, float]:
  """The mean, standard deviation and root mean square daily change of a (time, lat, lon) series, its cells weighted by
  `weights` (lat, lon), in float64 and one pass."""
  inside = weights.ravel() > 0
  weights = weights.ravel()[inside].astype(np.float64)
  days, total, squares, changes, last = series.sizes["time"], 0.0, 0.0, 0.0, None
  for start in range(0, days, _BLOCK):
    block = series.isel(time=slice(start, start + _BLOCK)).transpose("time", "lat", "lon").values
    values = block.reshape(len(block), -1)[:, inside].astype(np.float64)
    total += (values @ weights).sum()
    squares += (values**2 @ weights).sum()
    differences = np.diff(values, axis=0) if last is None else np.diff(values, axis=0, prepend=last)
    changes += (differences**2 @ weights).sum()
    last = values[-1:]
  norm = weights.sum()
  mean = total / (days * norm)
  return mean, np.sqrt(max(squares / (days * norm) - mean**2, 0.0)), np.sqrt(changes / ((days - 1) * norm))


def compute(store: xr.Dataset, configs: ScalesConfig) -> xr.Dataset:
  """The statistics (STATISTICS) of the variables of the training store that vary in time, per level."""
  if missing := [name for name in ("areacello", "seafrac") if name not in store]:
    raise ValueError(f"The store has no {missing}, needed to weight the cells")
  sea_area = (store["areacello"].astype(np.float64) * store["seafrac"]).transpose("depth", "lat", "lon").values
  period = store.attrs["climatology_period"]
  days = store.sel(time=slice(*period))
  if days.sizes["time"] < 2:
    raise ValueError(f"The store has fewer than two days of the climatology's period, {period}")
  names = [str(name) for name, values in store.data_vars.items() if "time" in values.dims]
  tasks = [
    (name, level) for name in names for level in range(store.sizes["depth"] if "depth" in store[name].dims else 1)
  ]

  def compute_task(task: tuple[str, int]) -> tuple[float, float, float]:
    name, level = task
    series = days[name].isel(depth=level) if "depth" in days[name].dims else days[name]
    statistics = level_statistics(series, sea_area[level])
    if not np.isfinite(statistics).all() or min(statistics[1:]) <= 0:
      raise ValueError(f"{name}, level {level}: mean, std and daily change {statistics}: missing or constant values")
    return statistics

  with concurrent.futures.ThreadPoolExecutor(configs.num_workers) as executor:
    computed = dict(zip(tasks, executor.map(compute_task, tasks), strict=True))
  result = {}
  for name in names:
    if "depth" in store[name].dims:
      values = np.array([computed[name, level] for level in range(store.sizes["depth"])]).T
      result[name] = (("statistic", "depth"), values.astype(np.float32))
    else:
      result[name] = (("statistic",), np.array(computed[name, 0], np.float32))
  attrs = {
    **store.attrs,
    "title": "Mean, standard deviation and root mean square daily change of the training store, per variable and level",
    "comment": f"Over the sea, weighted by sea area, and the days {period[0]} to {period[1]} (moby-dick compute-scales).",
  }
  return xr.Dataset(result, coords={"statistic": list(STATISTICS), "depth": store["depth"]}, attrs=attrs)


def write_scales_store(store_path: str, output_path: pathlib.Path, configs: ScalesConfig, overwrite: bool) -> None:
  """Write the statistics of the training store at store_path to output_path."""
  scales = compute(open_store(store_path, configs.io_threads), configs)
  for name, values in scales.data_vars.items():
    logger.info(f"{name}: {', '.join(f'{s} {values.sel(statistic=s).values}' for s in STATISTICS)}")
  scales.to_zarr(output_path, mode="w" if overwrite else "w-", zarr_format=3, consolidated=True)
