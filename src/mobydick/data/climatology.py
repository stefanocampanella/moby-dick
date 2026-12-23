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
"""The climatology of the local copy of the dataset (moby-dick compute-climatology), with its linear trend.

Every time-dependent variable is fitted by least squares at each cell and level, over the days of a period, with

    normal(t) = mean + trend tau + sum over k = 1, ..., K of cosk cos(2 pi k tau) + sink sin(2 pi k tau),

tau the time from the epoch (the middle of the period) in years of 365.2425 days: a constant, a linear trend (for the
variables chosen) and K annual harmonics, fitted together, so that a trend is not taken for a seasonal cycle nor the
reverse, whatever the days the period starts and ends on. The store holds the coefficients; `evaluate` gives the normal
of any date.

Precipitation, 0 on most days and skewed on the others, has two statistics per day of the year instead, over a Gaussian
window of days and without a trend: the probability of a wet day, and the mean over the wet days of the logarithm of the
amount over the threshold. That mean is shrunk towards the one of the whole year at the cell, and this towards the
global one, by a few days' worth of weight, so that cells with few wet days, or none, have a finite one.
"""

import concurrent.futures
import datetime
import logging
import pathlib
from collections.abc import Iterator
from typing import Any

import numpy as np
import scipy.ndimage
import xarray as xr

from mobydick.data.calendar import climatology_index
from mobydick.data.config import ClimatologyConfig, PrecipitationConfig
from mobydick.data.source import open_store

logger = logging.getLogger(__name__)

DAYS_PER_YEAR = 365.2425
# Days read at a time of one level.
_BLOCK = 256
# Largest condition number of the terms of a fit: it is about 10 for a year or more, and 800 for 250 days with 4
# harmonics.
_MAX_CONDITION = 1e3


def coefficient_names(harmonics: int) -> list[str]:
  """The labels of the coefficients, in the order of the columns of `basis`."""
  return ["mean", "trend", *(f"{f}{k}" for k in range(1, harmonics + 1) for f in ("cos", "sin"))]


def basis(time: xr.DataArray, epoch: np.datetime64, harmonics: int) -> xr.DataArray:
  """The value of each term of the normal at each time, (time, coefficient) in float64."""
  years = ((time.values - epoch) / np.timedelta64(1, "D")) / DAYS_PER_YEAR
  columns = [np.ones_like(years), years]
  for k in range(1, harmonics + 1):
    columns += [np.cos(2 * np.pi * k * years), np.sin(2 * np.pi * k * years)]
  coordinates = {"time": time.values, "coefficient": coefficient_names(harmonics)}
  return xr.DataArray(np.stack(columns, axis=1), dims=("time", "coefficient"), coords=coordinates)


def climatology_basis(climatology: xr.Dataset, time: xr.DataArray) -> xr.DataArray:
  """`basis` with the epoch and harmonics of a climatology."""
  harmonics = (climatology.sizes["coefficient"] - 2) // 2
  return basis(time, np.datetime64(climatology.attrs["epoch"]), harmonics)


def evaluate(climatology: xr.Dataset, name: str, time: xr.DataArray) -> xr.DataArray:
  """The normal of a variable at each time, in its units: time first, then the variable's other dimensions (float64)."""
  terms = climatology_basis(climatology, time)
  return xr.dot(terms, climatology[name].astype(np.float64), dim="coefficient").rename(name)


def _blocks(series: xr.DataArray) -> Iterator[tuple[slice, np.ndarray]]:
  """The values of a (time, ...) series, a block of days at a time, as (days, cells)."""
  for start in range(0, series.sizes["time"], _BLOCK):
    days = slice(start, start + _BLOCK)
    values = series.isel(time=days).transpose("time", ...).values
    yield days, values.reshape(len(values), -1)


def fit(series: xr.DataArray, terms: np.ndarray, trend: bool) -> np.ndarray:
  """The least-squares coefficients of a (time, ...) series on the columns of `terms` (the trend's 0 without it), as
  (coefficient, ...) in float32; NaN at the cells without values.

  Every cell must have values on all days or on none (the sea of the dataset does not change), so that all share the
  matrix of the normal equations, accumulated with the products of the terms and the values in one pass (float64).
  """
  used = np.array([True, trend] + [True] * (terms.shape[1] - 2))
  columns = terms[:, used]
  products = missing = np.zeros(())
  for days, values in _blocks(series):
    missing = missing + np.isnan(values).sum(axis=0)
    products = products + columns[days].T @ values.astype(np.float64)
  if np.any((missing > 0) & (missing < len(terms))):
    raise ValueError(f"{series.name}: cells with values on some days only; the fit needs all or none")
  coefficients = np.zeros((terms.shape[1], missing.size), np.float32)
  coefficients[used] = np.linalg.solve(columns.T @ columns, products)
  shape = tuple(size for dim, size in series.sizes.items() if dim != "time")
  return coefficients.reshape(terms.shape[1], *shape)


def _window_sum(values: np.ndarray, configs: PrecipitationConfig) -> np.ndarray:
  """Sums over the days of the year around each one (first axis, periodic), weighted by a Gaussian that is 1 at the
  centre, so that the sum of a count is a number of days."""
  offsets = np.arange(-(configs.window // 2), configs.window // 2 + 1)
  weights = np.exp(-0.5 * (offsets / configs.window_scale) ** 2)
  return scipy.ndimage.convolve1d(values, weights, axis=0, mode="wrap")


def fit_precipitation(series: xr.DataArray, configs: PrecipitationConfig) -> tuple[np.ndarray, np.ndarray]:
  """The probability of a wet day and the mean logarithm of (amount / threshold) on wet days, per day of a 365-day year
  and cell, as (day, lat, lon) in float32.

  The mean of a day of the year is (S + k m) / (W + k): W the number of wet days in the window (weighted), S the sum of
  their logarithms, k `prior_days`, and m the same with the wet days of the whole year in place of the window's and the
  mean over the globe (cells weighted by the cosine of the latitude) in place of m.
  """
  bins = climatology_index(series["time"])
  cells = series.sizes["lat"] * series.sizes["lon"]
  days = np.bincount(bins, minlength=365).astype(np.float64)
  wet_days, log_sums = np.zeros((365, cells)), np.zeros((365, cells))
  for block, values in _blocks(series.transpose("time", "lat", "lon")):
    if np.isnan(values).any():
      raise ValueError(f"{series.name}: missing values; precipitation needs all of them")
    for index, day in enumerate(bins[block]):
      amounts = values[index].astype(np.float64)
      wet = amounts >= configs.threshold
      wet_days[day] += wet
      log_sums[day, wet] += np.log(amounts[wet] / configs.threshold)
  prior = configs.prior_days
  area = np.repeat(np.cos(np.deg2rad(series["lat"].values.astype(np.float64))).clip(0), series.sizes["lon"])
  yearly_days, yearly_sums = wet_days.sum(axis=0), log_sums.sum(axis=0)
  if not (area * yearly_days).sum() > 0:
    raise ValueError(f"{series.name}: no value reaches the threshold {configs.threshold} of a wet day")
  global_mean = (area * yearly_sums).sum() / (area * yearly_days).sum()
  yearly_mean = (yearly_sums + prior * global_mean) / (yearly_days + prior)
  window_days = _window_sum(wet_days, configs)
  log_mean = (_window_sum(log_sums, configs) + prior * yearly_mean) / (window_days + prior)
  # Days of the year far from any day fitted (a period shorter than a year) have the share of the whole period.
  window_total = _window_sum(days, configs)[:, None]
  yearly_share = yearly_days / days.sum()
  probability = np.where(window_total > 0, window_days / np.where(window_total > 0, window_total, 1), yearly_share)
  shape = (365, series.sizes["lat"], series.sizes["lon"])
  return probability.astype(np.float32).reshape(shape), log_mean.astype(np.float32).reshape(shape)


def _period(dataset: xr.Dataset, period: tuple[datetime.date, datetime.date] | None) -> xr.Dataset:
  """The days of the period (inclusive), which the dataset must cover without gaps: else the fit would be of other
  days."""
  if period is not None:
    start, end = (np.datetime64(day, "D") for day in period)
    first, last = dataset["time"].values[[0, -1]].astype("datetime64[D]")
    if start < first or end > last:
      raise ValueError(f"The period {start} to {end} is not covered by the dataset, {first} to {last}")
    dataset = dataset.sel(time=slice(start, end + np.timedelta64(1, "D") - np.timedelta64(1, "ns")))
  days = dataset["time"].values
  if gaps := np.flatnonzero(np.diff(days) != np.timedelta64(1, "D")).tolist():
    after, before = days[gaps[0] : gaps[0] + 2].astype("datetime64[D]")
    raise ValueError(f"The dataset is not daily: {len(gaps)} gap(s), the first between {after} and {before}")
  return dataset


def compute(dataset: xr.Dataset, configs: ClimatologyConfig) -> xr.Dataset:
  """The climatology of the time-dependent variables of the dataset (the local copy, opened lazily).

  Levels are fitted at the same time, `num_workers` of them, each in memory for a block of days only.
  """
  names = [str(name) for name, values in dataset.data_vars.items() if "time" in values.dims]
  rain = configs.precipitation
  if unknown := sorted({*configs.trend, *([rain.variable] if rain else [])} - set(names)):
    raise ValueError(f"Not time-dependent variables of the dataset: {unknown}")
  dataset = _period(dataset, configs.period)
  time = dataset["time"]
  epoch = time.values[0] + (time.values[-1] - time.values[0]) / 2
  terms = basis(time, epoch, configs.harmonics)
  # The normal equations square the condition number: beyond this one, their solution is rounding errors.
  if np.linalg.cond(terms.values) > _MAX_CONDITION:
    raise ValueError(f"{time.size} days are too few to tell a trend and {configs.harmonics} harmonics apart")

  fields = {name: dataset[name].dims[1:] for name in names if rain is None or name != rain.variable}
  tasks = [
    (name, level)
    for name, dims in fields.items()
    for level in (range(dataset.sizes["depth"]) if "depth" in dims else [None])
  ]

  def fit_task(task: tuple[str, int | None]) -> np.ndarray:
    name, level = task
    series = dataset[name] if level is None else dataset[name].isel(depth=level)
    coefficients = fit(series, terms.values, trend=name in configs.trend)
    logger.info(f"Fitted {name}" + ("" if level is None else f", level {level}"))
    return coefficients

  with concurrent.futures.ThreadPoolExecutor(configs.num_workers) as executor:
    fitted = dict(zip(tasks, executor.map(fit_task, tasks), strict=True))
  result = {}
  for name, dims in fields.items():
    if "depth" in dims:
      dims = ("depth", *(dim for dim in dims if dim != "depth"))
      values = np.stack([fitted[name, level] for level in range(dataset.sizes["depth"])], axis=1)
    else:
      values = fitted[name, None]
    attrs = {key: value for key, value in dataset[name].attrs.items() if key in ("units", "long_name")}
    result[name] = (("coefficient", *dims), values, attrs)
  coordinates: dict[str, Any] = {name: dataset[name] for name in ("depth", "lat", "lon") if name in dataset}
  coordinates["coefficient"] = terms["coefficient"].values
  if rain is not None:
    probability, log_mean = fit_precipitation(dataset[rain.variable], rain)
    dims = ("day", "lat", "lon")
    result[f"{rain.variable}_wet_probability"] = (
      dims,
      probability,
      {"long_name": "probability of a wet day", "units": "1"},
    )
    long_name = f"mean over wet days of ln({rain.variable} / {rain.threshold:g})"
    result[f"{rain.variable}_log_mean"] = (dims, log_mean, {"long_name": long_name, "units": "1"})
    coordinates["day"] = ("day", np.arange(365), {"long_name": "day of a 365-day year (February 29 is February 28)"})
  attrs = {name: value for name, value in dataset.attrs.items() if str(name).startswith("input_")}
  attrs.update(
    title="Climatology and linear trend",
    comment="normal(t) = mean + trend tau + sum over k of cosk cos(2 pi k tau) + sink sin(2 pi k tau), tau the days "
    f"from the epoch over {DAYS_PER_YEAR}; the trend is per year (moby-dick compute-climatology).",
    epoch=str(epoch.astype("datetime64[s]")),
    period=[str(day) for day in time.values[[0, -1]].astype("datetime64[D]")],
    settings=configs.model_dump_json(),
  )
  return xr.Dataset(result, coords=coordinates, attrs=attrs)


def write_climatology_store(
  dataset_path: str, output_path: pathlib.Path, configs: ClimatologyConfig, overwrite: bool = False
) -> None:
  """Write the climatology of the local copy at dataset_path to output_path, one chunk per coefficient (or day)."""
  climatology = compute(open_store(dataset_path, configs.io_threads), configs)
  encoding = {name: {"chunks": (1, *values.shape[1:])} for name, values in climatology.data_vars.items()}
  logger.info(f"Writing the climatology to {output_path}")
  climatology.to_zarr(output_path, mode="w" if overwrite else "w-", encoding=encoding, zarr_format=3, consolidated=True)
