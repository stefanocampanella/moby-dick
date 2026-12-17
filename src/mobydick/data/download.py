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
"""Write the standardized anomalies of a dataset, its mask and the tendency statistics to local Zarr stores.

The dataset and its statistics are read from Icechunk repositories (a local path, or s3://bucket/prefix read
anonymously) at a branch, tag or snapshot; the snapshots read are recorded in the attributes of the outputs.
Time-dependent variables become anomaly z-scores with respect to a 365-day climatology and anomaly standard deviation,
static variables are min-max normalized, missing values are filled with 0 and all variables are float32. Training
reads these stores (mobydick.data.source.StandardizedAnomalySource), adding the batch dimension and relative time.
"""

import logging
import pathlib
import time
from collections.abc import Hashable

import dask
import dask.array
import humanize
import icechunk
import numcodecs
import numpy as np
import tensorstore
import xarray as xr
import xarray_tensorstore
from dask.diagnostics import ProgressBar
from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec, TransposeCodec

from mobydick.data.config import CompressorConfig, DownloadConfig, MaskDownloadConfig, TendencyStdConfig
from mobydick.data.source import get_tensorstore_context

logger = logging.getLogger(__name__)

# Dimensions with one chunk per index; arrays are whole along the others.
_CHUNKED_DIMS = ("time", "depth")

# Day of year of February 29 (1-based).
_FEB_29 = 60


def climatology_index(time: xr.DataArray) -> np.ndarray:
  """Return the index of each date in a 365-day climatology with time coordinates 0, ..., 364.

  In leap years, February 29 takes the values of February 28 and later days are shifted back by one.
  """
  dayofyear = time.dt.dayofyear.values
  after_feb_28 = time.dt.is_leap_year.values & (dayofyear >= _FEB_29)
  return dayofyear - 1 - after_feb_28


def _repository(location: str, region: str | None) -> icechunk.Repository:
  """Open the Icechunk repository at a local path or at s3://bucket/prefix (read anonymously, in region; None: the
  region of the environment, which the S3 client requires)."""
  if location.startswith("s3://"):
    bucket, _, prefix = location.removeprefix("s3://").partition("/")
    storage = icechunk.s3_storage(bucket=bucket, prefix=prefix.rstrip("/") or None, region=region, anonymous=True)
  elif "://" in location:
    raise ValueError(f"{location}: expected a local path or s3://bucket/prefix")
  else:
    storage = icechunk.local_filesystem_storage(location)
  return icechunk.Repository.open(storage)


def read_session(location: str, ref: str = "main", region: str | None = None) -> icechunk.Session:
  """A read-only session of the repository at location, at a branch, a tag or a snapshot id (tried in this order);
  region: that of a repository on S3."""
  logger.info(f"Opening {location} at {ref}")
  repository = _repository(location, region)
  if ref in repository.list_branches():
    return repository.readonly_session(branch=ref)
  if ref in repository.list_tags():
    return repository.readonly_session(tag=ref)
  return repository.readonly_session(snapshot_id=ref)


def open_input(session: icechunk.Session, group: str | None = None) -> xr.Dataset:
  """Open a group of an Icechunk session lazily, without Dask: `standardize` chunks the arrays as they are written
  (with one Dask chunk per Zarr chunk, a chunk is one day and level, so the shards would hold one level).

  Data variables are undecoded (e.g. masks keep their integer type); coordinates are decoded by xarray. Undecoded
  variables keep their `_FillValue` among the attributes, where it would become the fill value of the outputs (a NaN
  fill of a float mask turns into `True` in the boolean mask store, so that every sea point reads as missing): it is
  dropped, as missing values are NaN in the floats read and the outputs set their own encoding.
  """
  dataset = xr.open_zarr(session.store, group=group, consolidated=False, mask_and_scale=False, chunks=None)
  for variable in dataset.variables.values():
    variable.attrs.pop("_FillValue", None)
  return dataset


def _provenance(**sessions: tuple[str, icechunk.Session]) -> dict[str, str]:
  """Attributes recording the repository and snapshot of each input, e.g. input_dataset, input_dataset_snapshot."""
  attrs = {}
  for name, (location, session) in sessions.items():
    attrs[f"input_{name}"] = location
    attrs[f"input_{name}_snapshot"] = session.snapshot_id
  return attrs


def open_standardized(path: str, io_threads: int) -> xr.Dataset:
  """Open a local standardized store (written by moby-dick download) lazily with TensorStore, keeping its depth
  dimension."""
  logger.info(f"Opening {path}")
  context = get_tensorstore_context(io_threads)
  return xarray_tensorstore.open_zarr(path, context=context, mask_and_scale=False, consolidated=True)


def _write_chunks(variable: xr.Variable, configs: DownloadConfig) -> dict[str, int]:
  """Timesteps per Dask chunk: a v3 shard, also used for v2 to keep the graph small. Other dimensions are whole."""
  if "time" not in variable.dims:
    return {}
  return {"time": configs.depth_time_shard if "depth" in variable.dims else configs.time_shard}


def _variable_masks(dataset: xr.Dataset, configs: DownloadConfig) -> dict[Hashable, xr.DataArray]:
  """Boolean mask of each masked variable (read into memory); a mask with depth masks variables without it by level 0."""
  masks = {}
  for mask_name, names in configs.masks.items():
    if mask_name not in dataset:
      raise ValueError(f"Mask {mask_name!r} not in the dataset")
    mask = _as_bool(dataset[mask_name])
    for name in names:
      if name not in dataset:
        raise ValueError(f"Variable {name!r} of mask {mask_name!r} not in the dataset")
      if "depth" in mask.dims and "depth" not in dataset[name].dims:
        masks[name] = mask.isel(depth=0, drop=True)
      else:
        masks[name] = mask
  return masks


def _as_bool(mask: xr.DataArray) -> xr.DataArray:
  """A mask as booleans, read into memory: non-zero values are True, missing ones (NaN) False."""
  return mask.compute().fillna(0).astype(bool).drop_encoding()


def _check_finite(values: xr.DataArray, name: Hashable) -> xr.DataArray:
  """Fail, when computed, on values that are not finite: missing data must be outside the variable's mask."""

  def check(block: np.ndarray) -> np.ndarray:
    if not np.isfinite(block).all():
      raise ValueError(f"{name}: non-finite values inside its mask (or without a mask); check the inputs and masks")
    return block

  return xr.apply_ufunc(check, values, dask="parallelized", output_dtypes=[values.dtype])


def _anomaly_std_floor(anomaly_std: xr.DataArray, inside: xr.DataArray | None) -> xr.DataArray:
  """Smallest positive anomaly_std inside the mask, per depth level (one level at a time, to bound memory).

  As a floor it leaves the in-sample z-scores unchanged and keeps out-of-sample values with a zero anomaly_std finite.
  Levels without positive values take the smallest value of the other levels (1 if there is none).
  """

  def smallest_positive(std: xr.DataArray, mask: xr.DataArray | None) -> float:
    values = std.values
    positive = values > 0
    if mask is not None:
      positive &= np.broadcast_to(mask.transpose(*std.dims[1:]).values, values.shape)
    return float(values[positive].min()) if positive.any() else np.nan

  if "depth" not in anomaly_std.dims:
    floors = np.array(smallest_positive(anomaly_std, inside))
    dims, coords = (), {}
  else:
    floors = np.array(
      [
        smallest_positive(
          anomaly_std.isel(depth=level),
          None if inside is None else inside.isel(depth=level) if "depth" in inside.dims else inside,
        )
        for level in range(anomaly_std.sizes["depth"])
      ]
    )
    dims, coords = ("depth",), {"depth": anomaly_std["depth"]}
  if np.isnan(floors).all():
    floors = np.ones_like(floors)
  floors = np.where(np.isnan(floors), np.nanmin(floors), floors)
  return xr.DataArray(floors.astype(np.float32), dims=dims, coords=coords)


def _min_max(values: xr.DataArray, inside: xr.DataArray | None) -> xr.DataArray:
  """Min-max normalize a static field over the points inside its mask; integer fields (masks) are only cast."""
  if not np.issubdtype(values.dtype, np.floating):
    return values.astype(np.float32)
  values = values.compute()
  inside_values = values if inside is None else values.where(inside)
  minimum = inside_values.min()
  span = inside_values.max() - minimum
  return ((values - minimum) / span.where(span != 0, 1)).astype(np.float32)


def standardize(
  dataset: xr.Dataset,
  climatology: xr.Dataset,
  anomaly_std: xr.Dataset,
  configs: DownloadConfig,
) -> xr.Dataset:
  """Return the anomaly z-scores of the time-dependent variables and the normalized static variables (lazily).

  - z = (x - climatology) / max(anomaly_std, floor), with the floor of `_anomaly_std_floor`; z = 0 where x equals the
    climatology within `equal_tolerance` float32 epsilons, whatever the anomaly_std (constant series).
  - Outside `reference_period`, if set, |z| is capped at its largest value inside it, per variable and level.
  - Static variables, including `static_variables` (from their first timestep), are min-max normalized.
  - Values outside the variable's mask (`masks`) are 0; non-finite values elsewhere are an error.
  """
  static = set(configs.static_variables)
  if unknown := sorted(static - set(dataset.data_vars)):
    raise ValueError(f"Static variables not in the dataset: {unknown}")
  missing = [
    name
    for name, values in dataset.data_vars.items()
    if "time" in values.dims and name not in static and (name not in climatology or name not in anomaly_std)
  ]
  if missing:
    raise ValueError(f"Time-dependent variables without climatology or anomaly_std: {missing}")
  masks = _variable_masks(dataset, configs)

  # Align climatology and anomaly_std with the timeseries; the lazy indexing reads only the selected days.
  index = climatology_index(dataset["time"])
  aligned_climatology = climatology.isel(time=index).assign_coords(time=dataset["time"])
  aligned_anomaly_std = anomaly_std.isel(time=index).assign_coords(time=dataset["time"])
  if configs.reference_period is None:
    in_period = None
  else:
    start, end = (np.datetime64(day, "ns") for day in configs.reference_period)
    in_period = (dataset["time"] >= start) & (dataset["time"] <= end + np.timedelta64(1, "D") - np.timedelta64(1, "ns"))
    if bool(in_period.all()):
      in_period = None

  standardized = {}
  for name, values in dataset.data_vars.items():
    inside = masks.get(name)
    if "time" not in values.dims or name in static:
      if "time" in values.dims:
        values = values.isel(time=0, drop=True)
      # One chunk, as written (in memory after the normalization).
      result = _min_max(values, inside).chunk({})
    else:
      chunks = _write_chunks(values.variable, configs)
      x = values.chunk(chunks)
      mean = aligned_climatology[name].chunk(chunks)
      std = aligned_anomaly_std[name].chunk(chunks)
      floor = _anomaly_std_floor(anomaly_std[name], inside)
      # NaN anomaly_std stays NaN (an error inside the mask): xr.where, not a maximum.
      result = (x - mean) / xr.where(std < floor, floor, std)
      tolerance = configs.equal_tolerance * np.finfo(np.float32).eps
      equal = abs(x - mean) <= tolerance * xr.ufuncs.maximum(abs(x), abs(mean))
      result = xr.where(equal, 0.0, result)
      if in_period is not None:
        reduced = [dim for dim in result.dims if dim != "depth"]
        cap = abs(result.where(in_period)).max(reduced)
        result = xr.where(in_period, result, result.clip(-cap, cap))
    if inside is not None:
      result = result.where(inside, 0.0)
    standardized[name] = _check_finite(result.astype(np.float32), name)

  result = xr.Dataset(standardized, attrs=dataset.attrs).drop_encoding()
  result.attrs["history"] = (
    f"{dataset.attrs.get('history', '')}\n"
    "Standardized anomalies: z = (x - climatology) / max(anomaly_std, smallest positive anomaly_std), 0 where x equals "
    f"the climatology within {configs.equal_tolerance:g} float32 epsilons; static variables min-max normalized; 0 "
    "outside the masks of the variables (moby-dick download)."
  ).strip()
  return result


def _subchunk_transpose(variable: xr.Variable, configs: DownloadConfig) -> tuple[int, ...] | None:
  """Order of a transpose codec applied before sharding, or None.

  Writers fill shards in lexicographic order of their chunk grid: reversing the chunked dimensions yields the
  colexicographic order. Chunks are single indices along those dimensions, so their contents are unchanged.
  """
  chunked = [axis for axis, dim in enumerate(variable.dims) if dim in _CHUNKED_DIMS]
  if configs.subchunk_order == "lexicographic" or len(chunked) < 2:
    return None
  order = list(range(variable.ndim))
  for axis, transposed in zip(chunked, reversed(chunked), strict=True):
    order[axis] = transposed
  return tuple(order)


def _compressor(blosc: CompressorConfig, zarr_format: int) -> numcodecs.Blosc | BloscCodec:
  if zarr_format == 2:
    shuffle = {
      "noshuffle": numcodecs.Blosc.NOSHUFFLE,
      "shuffle": numcodecs.Blosc.SHUFFLE,
      "bitshuffle": numcodecs.Blosc.BITSHUFFLE,
    }[blosc.shuffle]
    return numcodecs.Blosc(cname=blosc.cname, clevel=blosc.clevel, shuffle=shuffle)
  return BloscCodec(cname=blosc.cname, clevel=blosc.clevel, shuffle=blosc.shuffle)


def get_encoding(dataset: xr.Dataset, configs: DownloadConfig) -> dict[Hashable, dict]:
  """One chunk per timestep and depth level, sharded along time in Zarr v3; static and coordinate arrays whole."""
  compressor = _compressor(configs.compressor, configs.zarr_format)
  encoding = {}
  for name, variable in dataset.variables.items():
    if name in dataset.coords or "time" not in variable.dims:
      encoding[name] = {"chunks": variable.shape, "compressors": compressor}
      continue
    chunks = tuple(1 if dim in _CHUNKED_DIMS else size for dim, size in variable.sizes.items())
    if configs.zarr_format == 2:
      encoding[name] = {"chunks": chunks, "compressors": compressor}
      continue
    # Shards are the Dask chunks (_write_chunks). The sharding codec is explicit to put the transpose codec, if any,
    # before it.
    order = _subchunk_transpose(variable, configs)
    encoding[name] = {
      "chunks": variable.data.chunksize,
      "filters": [] if order is None else [TransposeCodec(order=order)],
      "serializer": ShardingCodec(
        chunk_shape=chunks if order is None else tuple(chunks[axis] for axis in order),
        codecs=[BytesCodec(), compressor],
      ),
      "compressors": None,
    }
  return encoding


def write(
  standardized: xr.Dataset,
  output_path: pathlib.Path,
  configs: DownloadConfig,
  context: tensorstore.Context,
  overwrite: bool = False,
):
  """Write to a local Zarr store: metadata and coordinates with xarray, data variables with TensorStore."""
  # Without computing, to_zarr writes metadata and in-memory (coordinate) arrays only.
  standardized.to_zarr(
    output_path,
    mode="w" if overwrite else "w-",
    compute=False,
    encoding=get_encoding(standardized, configs),
    zarr_format=configs.zarr_format,
    consolidated=True,
  )
  driver = "zarr3" if configs.zarr_format == 3 else "zarr"
  names = list(standardized.data_vars)
  targets = [
    tensorstore.open(
      {
        "driver": driver,
        "kvstore": {"driver": "file", "path": str(output_path / str(name))},
      },
      context=context,
      open=True,
      write=True,
    )
    for name in names
  ]
  dask.array.store(
    [standardized[name].data for name in names],
    [target.result() for target in targets],
    lock=False,
  )


def get_mask(dataset: xr.Dataset, configs: MaskDownloadConfig) -> xr.DataArray:
  """Return the mask variable of the dataset at one depth level, as a boolean array without depth (read)."""
  if configs.name not in dataset:
    raise ValueError(f"Mask {configs.name!r} not in the dataset")
  mask = dataset[configs.name]
  if "time" in mask.dims:
    raise ValueError(f"Mask {configs.name!r} depends on time: expected a static variable")
  if "depth" in mask.dims:
    mask = mask.isel(depth=configs.level, drop=True)
  elif configs.level != 0:
    raise ValueError(f"Mask {configs.name!r} has no depth dimension: level must be 0")
  # The source encoding (e.g. an integer dtype and fill value) does not apply to booleans.
  mask = _as_bool(mask)
  mask.attrs["history"] = (
    f"{mask.attrs.get('history', '')}\n{configs.name} at depth position {configs.level}, as booleans (moby-dick "
    "download-mask)."
  ).strip()
  return mask


def tendency_std(standardized: xr.Dataset, configs: TendencyStdConfig) -> xr.Dataset:
  """Return the standard deviation of the one-step differences of the time-dependent variables (lazily).

  The mean of the differences is taken as zero: it is (x_N - x_1) / (N - 1), a telescopic sum, negligible for long
  series. For `zero_inflated` variables (e.g. sea ice, whose differences are mostly zero) only the non-zero differences
  count. Constant series have 0 (training excludes them from the loss). Squares are accumulated in float64; the result
  is float32, without the time dimension.
  """
  time_dependent = [name for name, values in standardized.data_vars.items() if "time" in values.dims]
  names = time_dependent if configs.variables is None else configs.variables
  unknown = [name for name in [*names, *configs.zero_inflated] if name not in time_dependent]
  if unknown:
    raise ValueError(f"Not time-dependent variables of the dataset: {unknown}")
  result = {}
  for name in names:
    # One depth level per chunk, as in the store: chunks along time only would hold all levels.
    values = standardized[name]
    values = values.chunk({"time": configs.time_chunk, **({"depth": 1} if "depth" in values.dims else {})})
    diffs = values.astype(np.float64).diff("time")
    squares = diffs * diffs
    if name in configs.zero_inflated:
      count = (diffs != 0).sum("time")
      variance = squares.sum("time") / count.where(count > 0, 1)
    else:
      variance = squares.mean("time")
    result[name] = xr.ufuncs.sqrt(variance).astype(np.float32).assign_attrs(standardized[name].attrs)
  dataset = xr.Dataset(result, attrs=standardized.attrs).drop_encoding()
  zero_inflated = [name for name in names if name in configs.zero_inflated]
  dataset.attrs["history"] = (
    f"{standardized.attrs.get('history', '')}\nStandard deviation of the one-step differences, assuming zero mean"
    f"{f', of the non-zero ones for {zero_inflated}' if zero_inflated else ''} (moby-dick compute-tendency-std)."
  ).strip()
  dataset.attrs.update(configs.attrs)
  return dataset


def write_mask_store(
  dataset_path: str,
  output_path: pathlib.Path,
  configs: MaskDownloadConfig,
  overwrite: bool = False,
  dataset_ref: str = "main",
) -> None:
  """Write the mask of the dataset repository at dataset_path (moby-dick download-mask) to output_path."""
  session = read_session(dataset_path, dataset_ref, configs.s3_region)
  mask = get_mask(open_input(session), configs)
  mask.attrs.update(_provenance(dataset=(dataset_path, session)))
  logger.info(f"Writing {configs.name} ({dict(mask.sizes)}, {int(mask.sum())} unmasked points) to {output_path}")
  mask.to_zarr(output_path, mode="w" if overwrite else "w-", zarr_format=configs.zarr_format, consolidated=True)


def write_tendency_std_store(
  standardized_path: str, output_path: pathlib.Path, configs: TendencyStdConfig, overwrite: bool = False
) -> None:
  """Write the tendency_std of the standardized store at standardized_path (moby-dick compute-tendency-std) to
  output_path. The attributes of the store (e.g. the input snapshots) are carried over."""
  standardized = open_standardized(standardized_path, configs.io_threads)
  result = tendency_std(standardized, configs)
  compressor = _compressor(configs.compressor, configs.zarr_format)
  encoding = {
    name: {
      "chunks": tuple(1 if dim == "depth" else size for dim, size in values.sizes.items()),
      "compressors": compressor,
    }
    for name, values in result.data_vars.items()
  }
  logger.info(f"Reading {humanize.naturalsize(standardized[list(result.data_vars)].nbytes)} of {standardized_path}")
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


def write_standardized_store(
  dataset_path: str,
  statistics_path: str,
  output_path: pathlib.Path,
  configs: DownloadConfig,
  overwrite: bool = False,
  dataset_ref: str = "main",
  statistics_ref: str = "main",
) -> None:
  """Write the standardized anomalies of the dataset repository at dataset_path (moby-dick download), with the
  statistics of the repository at statistics_path, to output_path."""
  dataset_session = read_session(dataset_path, dataset_ref, configs.s3_region)
  statistics_session = read_session(statistics_path, statistics_ref, configs.s3_region)
  dataset = open_input(dataset_session)
  if configs.period is not None:
    start, end = (np.datetime64(day, "D") for day in configs.period)
    dataset = dataset.sel(time=slice(start, end + np.timedelta64(1, "D") - np.timedelta64(1, "ns")))
    if dataset.sizes["time"] == 0:
      raise ValueError(f"No timesteps of {dataset_path} in the period {configs.period[0]} to {configs.period[1]}")
  climatology = open_input(statistics_session, configs.climatology_group)
  anomaly_std = open_input(statistics_session, configs.anomaly_std_group)

  standardized = standardize(dataset, climatology, anomaly_std, configs)
  standardized.attrs.update(
    _provenance(dataset=(dataset_path, dataset_session), statistics=(statistics_path, statistics_session))
  )
  logger.info(f"Writing {humanize.naturalsize(standardized.nbytes)} (uncompressed) to {output_path}")
  start_time = time.perf_counter()
  context = get_tensorstore_context(configs.io_threads)
  with (
    dask.config.set(scheduler="threads", num_workers=configs.num_workers),
    ProgressBar(dt=5),
  ):
    write(standardized, output_path, configs, context, overwrite=overwrite)
  logger.info(f"Done in {humanize.precisedelta(time.perf_counter() - start_time)}")
