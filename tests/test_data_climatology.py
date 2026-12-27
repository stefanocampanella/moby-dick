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
"""Tests of the climatology with its trend (mobydick.data.climatology): known coefficients recovered, the solution
against a direct least-squares fit, the days of a period, precipitation in cells with few wet days, and the command."""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner

from mobydick.data import climatology, commands
from mobydick.data.config import ClimatologyConfig, PrecipitationConfig
from mobydick.data.source import open_store

LAT, LON, DEPTH = 3, 4, 2
COORDINATES = {"depth": [0.5, 100.0], "lat": [-60.0, 0.0, 60.0], "lon": [0.0, 90.0, 180.0, 270.0]}
LAND = (1, 2)


def _dataset(start: str, end: str, seed: int = 0) -> xr.Dataset:
  """Daily thetao (with depth, NaN on a land column) and zos: a trend, a seasonal cycle and noise; and a static field."""
  rng = np.random.default_rng(seed)
  time = pd.date_range(start, end, freq="D")
  years = np.asarray((time - pd.Timestamp("2000-01-01")).days / climatology.DAYS_PER_YEAR)[:, None, None, None]
  shape = (len(time), DEPTH, LAT, LON)
  thetao = 10 + rng.normal(size=shape[1:]) * years + 3 * np.sin(2 * np.pi * years) + rng.normal(size=shape)
  thetao[:, :, *LAND] = np.nan
  zos = 0.1 * np.cos(4 * np.pi * years[:, 0]) + rng.normal(size=(len(time), LAT, LON))
  data = {
    "thetao": (("time", "depth", "lat", "lon"), thetao.astype(np.float32), {"units": "degrees_C"}),
    "zos": (("time", "lat", "lon"), zos.astype(np.float32)),
    "deptho": (("lat", "lon"), np.ones((LAT, LON), np.float32)),
  }
  return xr.Dataset(data, coords={"time": time, **COORDINATES}, attrs={"input_dataset_snapshot": "ABC"})


def _direct(series: np.ndarray, terms: np.ndarray) -> np.ndarray:
  """The fitted values of an ordinary least-squares fit, cell by cell."""
  flat = series.reshape(len(series), -1).astype(np.float64)
  return (terms @ np.linalg.lstsq(terms, flat, rcond=None)[0]).reshape(series.shape)


class TestFit:
  def test_recovers_known_coefficients(self):
    """A noiseless series made of the terms gives back their coefficients, also when the period ends in mid-year, where
    a trend fitted after a mean seasonal cycle would be mixed with it."""
    time = xr.DataArray(pd.date_range("1993-01-01", "1999-06-30"), dims="time")
    epoch = np.datetime64("1996-03-01")
    terms = climatology.basis(time, epoch, 2)
    expected = np.array([5.0, 0.3, 2.0, -1.0, 0.5, 0.25])
    series = xr.DataArray((terms.values @ expected)[:, None], dims=("time", "lat"), name="x")
    np.testing.assert_allclose(climatology.fit(series, terms.values, trend=True)[:, 0], expected, atol=1e-6)

  def test_without_a_trend(self):
    """Without a trend its coefficient is 0 and the others are those of a fit without that term."""
    dataset = _dataset("2000-01-01", "2003-06-30")
    terms = climatology.basis(dataset["time"], np.datetime64("2001-10-01"), 1).values
    fitted = climatology.fit(dataset["zos"], terms, trend=False)
    assert not fitted[1].any()
    direct = _direct(dataset["zos"].values, terms[:, [0, 2, 3]])
    np.testing.assert_allclose(np.tensordot(terms, fitted, axes=1), direct, atol=1e-5)

  def test_days_with_missing_values_fail(self):
    """A cell missing on some days only is an error: the cells share one matrix, and the sea does not change."""
    dataset = _dataset("2000-01-01", "2002-12-31")
    dataset["zos"][5, 0, 0] = np.nan
    terms = climatology.basis(dataset["time"], np.datetime64("2001-07-01"), 1).values
    with pytest.raises(ValueError, match="some days only"):
      climatology.fit(dataset["zos"], terms, trend=True)


class TestCompute:
  @pytest.fixture(scope="class")
  def dataset(self) -> xr.Dataset:
    return _dataset("2000-01-01", "2004-12-31")

  @pytest.mark.parametrize("harmonics", [0, 1, 4])
  def test_equals_a_direct_fit(self, dataset, harmonics):
    """The normals at the days fitted equal those of a least-squares solver that sees all days at once, with depth and
    without, and are NaN on land; static fields have none."""
    result = climatology.compute(dataset, ClimatologyConfig(harmonics=harmonics, trend=["thetao", "zos"]))
    assert set(result.data_vars) == {"thetao", "zos"}
    assert result.sizes["coefficient"] == 2 + 2 * harmonics
    terms = climatology.climatology_basis(result, dataset["time"]).values
    for name in ("thetao", "zos"):
      normal = climatology.evaluate(result, name, dataset["time"])
      assert normal.dims == dataset[name].dims
      sea = np.isfinite(dataset[name].values).all(axis=0)
      direct = _direct(np.nan_to_num(dataset[name].values), terms)
      np.testing.assert_allclose(normal.values[:, sea], direct[:, sea], atol=1e-5)
      assert np.isnan(normal.values[:, ~sea]).all()

  def test_anomalies_have_no_mean(self, dataset):
    """The anomalies of the days fitted average to zero at every cell, because the fit has a constant: the level means
    of the normalization are 0 for them."""
    result = climatology.compute(dataset, ClimatologyConfig(harmonics=2, trend=["zos"]))
    anomalies = dataset["zos"] - climatology.evaluate(result, "zos", dataset["time"])
    np.testing.assert_allclose(anomalies.mean("time").values, 0.0, atol=1e-6)

  def test_period(self, dataset):
    """Only the days of the period, the last included, are fitted, and the attributes say so: changing the days after it
    changes nothing (no validation day in the climatology)."""
    configs = ClimatologyConfig.model_validate(
      {"period": ["2000-01-01", "2003-06-30"], "harmonics": 2, "trend": ["zos", "thetao"]}
    )
    changed = dataset.copy(deep=True)
    changed["zos"].loc[{"time": slice("2003-07-01", None)}] = 1e6
    first, second = climatology.compute(dataset, configs), climatology.compute(changed, configs)
    np.testing.assert_array_equal(first["zos"].values, second["zos"].values)
    changed["zos"].loc[{"time": "2003-06-30"}] = 1e6
    assert not np.array_equal(first["zos"].values, climatology.compute(changed, configs)["zos"].values)
    assert first.attrs["period"] == ["2000-01-01", "2003-06-30"]
    assert first.attrs["input_dataset_snapshot"] == "ABC"

  def test_extrapolates_the_trend(self):
    """Beyond the period the normal goes on along the trend: with a slope of 1 per year, 5 years later it is 5 higher at
    the same time of the year."""
    time = pd.date_range("2000-01-01", "2003-12-31")
    years = np.asarray((time - time[0]).days / climatology.DAYS_PER_YEAR)
    dataset = xr.Dataset({"x": (("time", "lat"), years[:, None])}, coords={"time": time, "lat": [0.0]})
    result = climatology.compute(dataset, ClimatologyConfig(harmonics=1, trend=["x"]))
    days = xr.DataArray(pd.to_datetime(["2002-03-01", "2007-03-01"]), dims="time")
    first, second = climatology.evaluate(result, "x", days).values[:, 0]
    assert second - first == pytest.approx(1826 / climatology.DAYS_PER_YEAR, abs=1e-5)

  @pytest.mark.parametrize(
    ("settings", "message"),
    [
      ({"trend": ["waves"]}, "Not time-dependent"),
      ({"trend": ["deptho"]}, "Not time-dependent"),
      ({"precipitation": {}}, "Not time-dependent"),
      ({"period": ["1999-01-01", "2003-12-31"]}, "not covered"),
      ({"period": ["2000-01-01", "2000-01-05"]}, "too few"),
      # Of full rank, but the coefficients would be large, cancelling numbers with large rounding errors.
      ({"period": ["2000-01-01", "2000-05-31"]}, "too few"),
    ],
  )
  def test_invalid_requests(self, dataset, settings, message):
    """Variables without a time dimension or absent, a period outside the dataset (it would be cut silently) and one too
    short for the terms are errors."""
    with pytest.raises(ValueError, match=message):
      climatology.compute(dataset, ClimatologyConfig.model_validate(settings))

  def test_missing_days_are_an_error(self, dataset):
    """A copy that lacks days inside the period would be fitted on other days than the attributes say."""
    days = np.delete(np.arange(dataset.sizes["time"]), slice(300, 310))
    with pytest.raises(ValueError, match="the first between 2000-10-26 and 2000-11-06"):
      climatology.compute(dataset.isel(time=days), ClimatologyConfig(harmonics=2))


class TestPrecipitation:
  CONFIGS = PrecipitationConfig(threshold=1.0, window=5, window_scale=2.0, prior_days=2.0)
  # Cells never wet, wet once, twice, and wet on every other day with amounts of a seasonal mean.
  NEVER, ONCE, TWICE, OFTEN = (0, 0), (0, 1), (1, 0), (1, 1)

  @pytest.fixture(scope="class")
  def series(self) -> xr.DataArray:
    time = pd.date_range("2000-01-01", "2003-12-31")
    amounts = np.full((len(time), 2, 2), 0.5)
    amounts[(100, *self.ONCE)] = 50.0
    amounts[(100, *self.TWICE)], amounts[(465, *self.TWICE)] = 2.0, 8.0
    amounts[(slice(None, None, 2), *self.OFTEN)] = np.exp(1 + np.sin(2 * np.pi * np.arange(0, len(time), 2) / 365.25))
    return xr.DataArray(
      amounts, dims=("time", "lat", "lon"), coords={"time": time, "lat": [0.0, 0.0], "lon": [0.0, 1.0]}, name="tp"
    )

  @pytest.fixture(scope="class")
  def fitted(self, series) -> tuple[np.ndarray, np.ndarray]:
    return climatology.fit_precipitation(series, self.CONFIGS)

  def test_finite_everywhere(self, fitted):
    """Both statistics are finite at every cell and day, those of a cell that is never wet included."""
    for values in fitted:
      assert values.shape == (365, 2, 2) and np.isfinite(values).all()

  def test_few_wet_days_fall_back_on_the_yearly_and_global_means(self, series, fitted):
    """A cell never wet has the global mean on every day of the year; one wet once has, away from that day, its yearly
    mean, which is that day's value shrunk to the global one by the prior, and near the day a value closer to it. So one
    extreme day does not become the climatology of its season."""
    log_mean = fitted[1]
    logs = np.log(series.values)
    wet = series.values >= 1
    global_mean = logs[wet].mean()
    np.testing.assert_allclose(log_mean[(slice(None), *self.NEVER)], global_mean, rtol=1e-6)
    once = np.log(50.0)
    yearly = (once + 2 * global_mean) / 3
    values = log_mean[(slice(None), *self.ONCE)]
    np.testing.assert_allclose(values[300], yearly, rtol=1e-6)
    np.testing.assert_allclose(values[99], (once + 2 * yearly) / 3, rtol=1e-6)
    assert yearly < values[99] < once

  def test_many_wet_days_give_the_window_mean(self, series):
    """With a negligible prior, the log mean is the weighted mean of the wet days of the window over the years, and the
    probability the weighted share of wet days, computed here day by day."""
    configs = self.CONFIGS.model_copy(update={"prior_days": 1e-12})
    probability, log_mean = climatology.fit_precipitation(series, configs)
    bins = climatology.climatology_index(series["time"])
    amounts = series.values[(slice(None), *self.OFTEN)]
    for day in (0, 58, 59, 200, 364):
      distance = (bins - day + 182) % 365 - 182
      weights = np.where(abs(distance) <= 2, np.exp(-0.5 * (distance / 2.0) ** 2), 0.0)
      wet = amounts >= 1
      assert probability[(day, *self.OFTEN)] == pytest.approx((weights * wet).sum() / weights.sum(), rel=1e-5)
      expected = (weights[wet] * np.log(amounts[wet])).sum() / weights[wet].sum()
      assert log_mean[(day, *self.OFTEN)] == pytest.approx(expected, rel=1e-5)

  def test_a_record_shorter_than_a_year(self, series):
    """Days of the year that the record does not cover have the statistics of the whole record, not NaN."""
    probability, log_mean = climatology.fit_precipitation(series.isel(time=slice(0, 100)), self.CONFIGS)
    assert np.isfinite(probability).all() and np.isfinite(log_mean).all()
    assert probability[(200, *self.OFTEN)] == pytest.approx(0.5)

  def test_errors(self, series):
    """Missing values and a record without any wet day are errors."""
    missing = series.copy()
    missing[3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
      climatology.fit_precipitation(missing, self.CONFIGS)
    with pytest.raises(ValueError, match="no value reaches"):
      climatology.fit_precipitation(series, self.CONFIGS.model_copy(update={"threshold": 1e6}))


def test_command(local_copy_path, tmp_path):
  """moby-dick compute-climatology writes the coefficients and the statistics of precipitation of the local copy, with
  the period, the epoch, the snapshot and the final settings in the attributes, in a store that TensorStore reads."""
  output = tmp_path / "climatology.zarr"
  arguments = [local_copy_path, str(output), "--set", "harmonics=0", "--set", 'trend=["zos"]']
  arguments += ["--set", "precipitation.variable=tp", "--log-level", "warning"]
  result = CliRunner().invoke(commands.compute_climatology, arguments)
  assert result.exit_code == 0, result.output
  written, copy = open_store(str(output), 2), open_store(local_copy_path, 2)
  assert set(written.data_vars) == {"thetao", "zos", "ssrd", "siconc", "tp_wet_probability", "tp_log_mean"}
  np.testing.assert_allclose(
    written["thetao"].sel(coefficient="mean").values, copy["thetao"].mean("time", skipna=False).values, rtol=1e-6
  )
  assert written.attrs["input_dataset_snapshot"] == copy.attrs["input_dataset_snapshot"]
  settings = json.loads(written.attrs["settings"])
  assert settings["harmonics"] == 0 and settings["precipitation"]["threshold"] == 0.001
  assert CliRunner().invoke(commands.compute_climatology, arguments).exit_code != 0
