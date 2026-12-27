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
"""The standard deviation of the one-step differences of the training store (moby-dick compute-tendency-std)."""

import logging
import pathlib
import time

import dask
import humanize
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

from mobydick.data import zarr_store
from mobydick.data.config import TendencyStdConfig
from mobydick.data.source import open_store

logger = logging.getLogger(__name__)


def tendency_std(store: xr.Dataset, configs: TendencyStdConfig) -> xr.Dataset:
  """Return the standard deviation of the one-step differences of the time-dependent variables (lazily), over the
  days of `period` (all of them without it).

  The mean of the differences is taken as zero: it is (x_N - x_1) / (N - 1), a telescopic sum, negligible for long
  series. Constant series have 0 (training excludes them from the loss). Squares are accumulated in float64; the result
  is float32, without the time dimension.
  """
  time_dependent = [name for name, values in store.data_vars.items() if "time" in values.dims]
  names = time_dependent if configs.variables is None else configs.variables
  unknown = [name for name in names if name not in time_dependent]
  if unknown:
    raise ValueError(f"Not time-dependent variables of the dataset: {unknown}")
  if configs.period is not None:
    start, end = (np.datetime64(day, "D") for day in configs.period)
    store = store.sel(time=slice(start, end + np.timedelta64(1, "D") - np.timedelta64(1, "ns")))
    if store.sizes["time"] < 2:
      raise ValueError(f"Fewer than two timesteps in the period {configs.period[0]} to {configs.period[1]}")
  result = {}
  for name in names:
    # One depth level per chunk, as in the store: chunks along time only would hold all levels.
    values = store[name]
    values = values.chunk({"time": configs.time_chunk, **({"depth": 1} if "depth" in values.dims else {})})
    diffs = values.astype(np.float64).diff("time")
    variance = (diffs * diffs).mean("time")
    result[name] = xr.ufuncs.sqrt(variance).astype(np.float32).assign_attrs(store[name].attrs)
  dataset = xr.Dataset(result, attrs=store.attrs).drop_encoding()
  days = "all days" if configs.period is None else f"the days from {configs.period[0]} to {configs.period[1]}"
  dataset.attrs["history"] = (
    f"{store.attrs.get('history', '')}\nStandard deviation of the one-step differences over {days}, assuming "
    "zero mean (moby-dick compute-tendency-std)."
  ).strip()
  if configs.period is not None:
    dataset.attrs["period"] = [str(day) for day in configs.period]
  dataset.attrs.update(configs.attrs)
  return dataset


def write_tendency_std_store(
  store_path: str, output_path: pathlib.Path, configs: TendencyStdConfig, overwrite: bool = False
) -> None:
  """Write the tendency_std of the store at store_path (moby-dick compute-tendency-std) to
  output_path. The attributes of the store (e.g. the input snapshots) are carried over."""
  store = open_store(store_path, configs.io_threads)
  result = tendency_std(store, configs)
  compressor = zarr_store.compressor(configs.compressor, configs.zarr_format)
  encoding = {
    name: {
      "chunks": tuple(1 if dim == "depth" else size for dim, size in values.sizes.items()),
      "compressors": compressor,
    }
    for name, values in result.data_vars.items()
  }
  logger.info(f"Reading {humanize.naturalsize(store[list(result.data_vars)].nbytes)} of {store_path}")
  start_time = time.perf_counter()
  with (
    dask.config.set(scheduler="threads", num_workers=configs.num_workers),
    ProgressBar(dt=5),
  ):
    result.to_zarr(
      output_path,
      mode="w" if overwrite else "w-",
      encoding=encoding,
      zarr_format=configs.zarr_format,
      consolidated=True,
    )
  logger.info(f"Done in {humanize.precisedelta(time.perf_counter() - start_time)}")
