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
Time-dependent variables become anomaly z-scores with respect to a 365-day climatology and anomaly standard deviation
(precipitation-like variables two features of a hurdle encoding), static variables are min-max normalized (unless
written as they are), missing values are filled with 0 and all variables are float32; the top-of-atmosphere incident
solar radiation may be added. Training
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
import scipy.special
import tensorstore
import xarray as xr
import xarray_tensorstore
from dask.diagnostics import ProgressBar
from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec

from mobydick.data import windows
from mobydick.data.config import CompressorConfig, DownloadConfig, MaskDownloadConfig, TendencyStdConfig, ToaConfig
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
  """A mask as booleans, read into memory: True where positive (a sea fraction above 0, an integer mask of 1), False
  elsewhere and where missing (NaN)."""
  return (mask.compute() > 0).drop_encoding()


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


# Values per block of the hurdle score: its float64 temporaries take tens of MB instead of tens of GB per shard.
_SCORE_BLOCK = 1 << 22


def _gamma_scores(excess: np.ndarray, shape: np.ndarray) -> np.ndarray:
  """Normal scores of excesses under unit-scale Gamma distributions: Phi^-1 of the logarithm of the CDF below the
  median, minus Phi^-1 of that of the survival function above it. Where these underflow (below about 1e-308), their
  leading terms, exact to rounding there, replace them: k log x - log Gamma(k + 1) near 0 and (k - 1) log x - x -
  log Gamma(k) in the tail, so that every positive excess has a finite score."""
  with np.errstate(divide="ignore"):
    cdf = scipy.special.gammainc(shape, excess)
    lower = cdf < 0.5
    log_cdf = np.log(cdf[lower])
    asymptotic = shape[lower] * np.log(excess[lower]) - scipy.special.gammaln(shape[lower] + 1)
    log_cdf = np.where(np.isneginf(log_cdf), asymptotic, log_cdf)
    upper_shape, upper_excess = shape[~lower], excess[~lower]
    log_sf = np.log(scipy.special.gammaincc(upper_shape, upper_excess))
    asymptotic = (upper_shape - 1) * np.log(upper_excess) - upper_excess - scipy.special.gammaln(upper_shape)
    log_sf = np.where(np.isneginf(log_sf), asymptotic, log_sf)
  score = np.empty_like(excess)
  score[lower] = scipy.special.ndtri_exp(log_cdf)
  score[~lower] = -scipy.special.ndtri_exp(log_sf)
  return score


def _gamma_normal_score_block(x: np.ndarray, mean: np.ndarray, std: np.ndarray, threshold: float) -> np.ndarray:
  """`gamma_normal_score` of flat arrays, computing only the wet days with a distribution (in float64)."""
  # Comparisons with NaN are false.
  valid = (x >= threshold) & (std > 0) & (mean > threshold)
  x, mean, std = (values[valid].astype(np.float64) for values in (x, mean, std))
  m = mean - threshold
  shape, scale = (m / std) ** 2, std**2 / m
  # The excess in units of the scale; at 0 the CDF is 0 and the score -inf, so it is at least the smallest normal.
  excess = np.maximum((x - threshold) / scale, np.finfo(np.float64).tiny)
  result = np.zeros(valid.shape, np.float32)
  result[valid] = _gamma_scores(excess, shape)
  return result


def gamma_normal_score(x: np.ndarray, mean: np.ndarray, std: np.ndarray, threshold: float) -> np.ndarray:
  """Normal score of the excess of x over threshold where x is at or above it (a wet day), 0 elsewhere (NaN where x
  is): Phi^-1(F(x - threshold)), F the Gamma distribution with mean `mean - threshold` and standard deviation `std`
  (the statistics of the wet days), by moments (shape k = (m / std)^2, scale std^2 / m).

  Computed from the logarithms of the CDF below the median and of the survival function above it, so that the scores
  stay finite in both tails, in blocks of `_SCORE_BLOCK` values. 0 also where the statistics give no distribution
  (NaN, std <= 0 or mean <= threshold). float32, of the broadcast shape of the inputs.
  """
  x, mean, std = np.broadcast_arrays(x, mean, std)
  flat = [values.reshape(-1) for values in (x, mean, std)]
  result = np.empty(flat[0].size, np.float32)
  for start in range(0, result.size, _SCORE_BLOCK):
    block = slice(start, start + _SCORE_BLOCK)
    result[block] = _gamma_normal_score_block(*(values[block] for values in flat), threshold)
  result[np.isnan(flat[0])] = np.nan
  return result.reshape(x.shape)


def _hurdle(
  x: xr.DataArray, mean: xr.DataArray, std: xr.DataArray, probability: xr.DataArray, threshold: float
) -> tuple[xr.DataArray, xr.DataArray]:
  """The two features of a variable's hurdle encoding (lazily): its normal score on wet days (`gamma_normal_score`),
  and the wet-day indicator minus the wet-day probability (NaN where x is)."""
  score = xr.apply_ufunc(
    gamma_normal_score, x, mean, std, kwargs={"threshold": threshold}, dask="parallelized", output_dtypes=[np.float32]
  )
  wet = xr.where(x >= threshold, 1.0, 0.0).where(x.notnull()) - probability
  return score, wet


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
      "(moby-dick download).",
    },
  )


def standardize(
  dataset: xr.Dataset,
  climatology: xr.Dataset,
  anomaly_std: xr.Dataset,
  probability: xr.Dataset | None,
  configs: DownloadConfig,
) -> xr.Dataset:
  """Return the anomaly z-scores of the time-dependent variables and the normalized static variables (lazily);
  probability: the probabilities of the statistics, needed only by `hurdle`.

  - z = (x - climatology) / max(anomaly_std, floor), with the floor of `_anomaly_std_floor`; z = 0 where x equals the
    climatology within `equal_tolerance` float32 epsilons, whatever the anomaly_std (constant series).
  - Outside `reference_period`, if set, |z| is capped at its largest value inside it, per variable and level.
  - z = 0 where the climatology is below the value of `zero_below_climatology`.
  - `hurdle` variables are written as two features instead (`gamma_normal_score` and `<name>_wet`, the wet-day
    indicator minus `wet_day_probability` of probability).
  - The TOA incident solar radiation is added with `toa`.
  - Only `variables`, if set, are written. Static variables are min-max normalized, except `unnormalized` ones.
  - Values outside the variable's mask (`masks`) are 0; non-finite values elsewhere are an error.
  """
  if configs.variables is not None:
    if unknown := sorted(set(configs.variables) - set(dataset.data_vars)):
      raise ValueError(f"Variables not in the dataset: {unknown}")
    # Coordinates of dimensions no selected variable has (the bounds' bnds) would be dropped.
    dataset = dataset[configs.variables].assign_coords(dataset.coords)
  if not_static := sorted(name for name in configs.unnormalized if "time" in dataset[name].dims):
    raise ValueError(f"Unnormalized variables must be static: {not_static}")
  added = [f"{name}_wet" for name in configs.hurdle] + ([configs.toa.name] if configs.toa else [])
  if taken := sorted(set(added) & set(dataset.variables)):
    raise ValueError(f"Variables to add are already in the dataset: {taken}")
  if missing := sorted(name for name in [*configs.hurdle, *configs.zero_below_climatology] if name not in dataset):
    raise ValueError(f"hurdle and zero_below_climatology variables not in the dataset: {missing}")
  if configs.hurdle and (probability is None or configs.wet_day_probability not in probability):
    raise ValueError(f"hurdle needs the wet-day probability {configs.wet_day_probability!r} of the statistics")
  missing = [
    name
    for name, values in dataset.data_vars.items()
    if "time" in values.dims and (name not in climatology or name not in anomaly_std)
  ]
  if missing:
    raise ValueError(f"Time-dependent variables without climatology or anomaly_std: {missing}")
  masks = _variable_masks(dataset, configs)

  # Align climatology and anomaly_std with the timeseries; the lazy indexing reads only the selected days.
  index = climatology_index(dataset["time"])
  aligned_climatology = climatology.isel(time=index).assign_coords(time=dataset["time"])
  aligned_anomaly_std = anomaly_std.isel(time=index).assign_coords(time=dataset["time"])
  aligned_wet = None
  if configs.hurdle and probability is not None:
    aligned_wet = probability[configs.wet_day_probability].isel(time=index).assign_coords(time=dataset["time"])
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
    if name in configs.unnormalized:
      result = values.astype(np.float32).chunk({})
    elif "time" not in values.dims:
      # One chunk, as written (in memory after the normalization).
      result = _min_max(values, inside).chunk({})
    elif name in configs.hurdle and aligned_wet is not None:
      chunks = _write_chunks(values.variable, configs)
      result, wet = _hurdle(
        values.chunk(chunks),
        aligned_climatology[name].chunk(chunks),
        aligned_anomaly_std[name].chunk(chunks),
        aligned_wet.chunk(chunks),
        configs.hurdle[str(name)],
      )
      if inside is not None:
        result, wet = result.where(inside, 0.0), wet.where(inside, 0.0)
      standardized[name] = _check_finite(result.astype(np.float32), name)
      standardized[f"{name}_wet"] = _check_finite(wet.astype(np.float32), f"{name}_wet")
      continue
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
      if name in configs.zero_below_climatology:
        result = xr.where(mean < configs.zero_below_climatology[str(name)], 0.0, result)
      if in_period is not None:
        reduced = [dim for dim in result.dims if dim != "depth"]
        cap = abs(result.where(in_period)).max(reduced)
        result = xr.where(in_period, result, result.clip(-cap, cap))
    if inside is not None:
      result = result.where(inside, 0.0)
    standardized[name] = _check_finite(result.astype(np.float32), name)

  if configs.toa is not None:
    standardized[configs.toa.name] = _toa(
      dataset["time"], dataset["lat"], dataset["lon"], configs.toa, configs.time_shard
    )

  # The dataset's coordinates, bounds included (arithmetic with the statistics drops those that differ or are missing).
  result = xr.Dataset(standardized, coords=dataset.coords, attrs=dataset.attrs).drop_encoding()
  for name, threshold in configs.hurdle.items():
    result[name].attrs = {
      "long_name": f"Normal score of {name} on wet days",
      "units": "1",
      "threshold": threshold,
      "comment": f"Phi^-1(F({name} - {threshold:g})) on days with {name} >= {threshold:g}, F the Gamma distribution "
      "with the mean (minus the threshold) and standard deviation of the climatology and anomaly_std, fitted by moments; "
      "0 on the other days and where the statistics give no distribution (moby-dick download).",
    }
    result[f"{name}_wet"].attrs = {
      "long_name": f"Wet-day indicator of {name} minus its probability",
      "units": "1",
      "threshold": threshold,
      "comment": f"1 on days with {name} >= {threshold:g}, else 0, minus {configs.wet_day_probability} of the "
      "statistics (moby-dick download).",
    }
  for name, value in configs.zero_below_climatology.items():
    result[name].attrs["comment"] = f"z = 0 where the climatology is below {value:g} (moby-dick download)."
  rules = [
    (
      "z = (x - climatology) / max(anomaly_std, smallest positive anomaly_std), 0 where x equals the climatology "
      f"within {configs.equal_tolerance:g} float32 epsilons"
    ),
    *(
      f"0 where the climatology of {name} is below {value:g}" for name, value in configs.zero_below_climatology.items()
    ),
    *(
      f"{name} as {name}_wet (wet-day indicator at {threshold:g} minus {configs.wet_day_probability}) and the Gamma "
      "normal score on wet days"
      for name, threshold in configs.hurdle.items()
    ),
    f"static variables min-max normalized{f' except {configs.unnormalized}' if configs.unnormalized else ''}",
    "0 outside the masks of the variables",
    *([f"{configs.toa.name}: daily TOA incident solar radiation / {configs.toa.scale:g} J m-2"] if configs.toa else []),
  ]
  result.attrs["history"] = (
    f"{dataset.attrs.get('history', '')}\nStandardized anomalies: {'; '.join(rules)} (moby-dick download)."
  ).strip()
  return result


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
  """One chunk per timestep and depth level, sharded along time (Zarr v3); static and coordinate arrays whole."""
  compressor = _compressor(configs.compressor, 3)
  encoding = {}
  for name, variable in dataset.variables.items():
    if name in dataset.coords or "time" not in variable.dims:
      encoding[name] = {"chunks": variable.shape, "compressors": compressor}
      continue
    # Shards are the Dask chunks (_write_chunks). The sharding codec is explicit, with the chunks it holds.
    encoding[name] = {
      "chunks": variable.data.chunksize,
      "serializer": ShardingCodec(
        chunk_shape=tuple(1 if dim in _CHUNKED_DIMS else size for dim, size in variable.sizes.items()),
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
    zarr_format=3,
    consolidated=True,
  )
  names = list(standardized.data_vars)
  targets = [
    tensorstore.open(
      {
        "driver": "zarr3",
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
  series. Constant series have 0 (training excludes them from the loss). Squares are accumulated in float64; the result
  is float32, without the time dimension.
  """
  time_dependent = [name for name, values in standardized.data_vars.items() if "time" in values.dims]
  names = time_dependent if configs.variables is None else configs.variables
  unknown = [name for name in names if name not in time_dependent]
  if unknown:
    raise ValueError(f"Not time-dependent variables of the dataset: {unknown}")
  result = {}
  for name in names:
    # One depth level per chunk, as in the store: chunks along time only would hold all levels.
    values = standardized[name]
    values = values.chunk({"time": configs.time_chunk, **({"depth": 1} if "depth" in values.dims else {})})
    diffs = values.astype(np.float64).diff("time")
    variance = (diffs * diffs).mean("time")
    result[name] = xr.ufuncs.sqrt(variance).astype(np.float32).assign_attrs(standardized[name].attrs)
  dataset = xr.Dataset(result, attrs=standardized.attrs).drop_encoding()
  dataset.attrs["history"] = (
    f"{standardized.attrs.get('history', '')}\nStandard deviation of the one-step differences, assuming zero mean "
    "(moby-dick compute-tendency-std)."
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
  probability = open_input(statistics_session, configs.probability_group) if configs.hurdle else None

  standardized = standardize(dataset, climatology, anomaly_std, probability, configs)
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
