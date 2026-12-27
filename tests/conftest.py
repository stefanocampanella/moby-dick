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
"""Shared fixtures: small synthetic inputs of the downloader, shaped like the ocean dataset and its statistics."""

import dataclasses
import os
import pathlib
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import xarray as xr

if TYPE_CHECKING:
  from mobydick.graphs.mesh import MeshData
  from mobydick.training.config import TrainingConfig

# The tests run on CPU: without this, in a shell of the image (e.g. apptainer run) on a node without GPUs, the CUDA
# plugin fails to initialize ("No visible GPU devices") instead of falling back to the CPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# Plots are drawn without a display.
os.environ.setdefault("MPLBACKEND", "Agg")
# Four CPU devices, for the tests of data parallelism (pmap, shard_map). Set before jax is imported (none of the
# imports above does); the image sets XLA_FLAGS itself, so the flag is appended.
if "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

DEPTH, LAT, LON = 3, 4, 5
# Download settings matching the synthetic inputs (as configs/data/standardize.toml does for the real ones): every
# variable but the unused siconc, the sea fraction as the mask, the geometry written as it is, precipitation as a hurdle
# at 1 mm, shortwave radiation 0 at night, and the TOA incident solar radiation.
VARIABLES = ["thetao", "zos", "tp", "ssrd", "deptho", "seafrac", "lsm", "areacello", "volcello"]
MASKS = {"seafrac": ["thetao", "zos", "deptho"]}
UNNORMALIZED = ["seafrac", "areacello", "volcello"]
HURDLE = {"tp": 0.001}
ZERO_BELOW_CLIMATOLOGY = {"ssrd": 1.0e4}
TOA_NAME, TOA_SCALE = "toa_incident_solar_radiation", 1361.0 * 86400.0
TOA = {"name": TOA_NAME, "scale": TOA_SCALE}
DOWNLOAD_SETTINGS = {
  "variables": VARIABLES,
  "masks": MASKS,
  "unnormalized": UNNORMALIZED,
  "hurdle": HURDLE,
  "zero_below_climatology": ZERO_BELOW_CLIMATOLOGY,
  "toa": TOA,
}
# Points of zos with a zero anomaly_std on 2020-03-01 (climatology day 59): equal to the climatology, and not.
ZOS_EQUAL, ZOS_UNEQUAL = (0, 1), (1, 1)
LAND_COLUMN = (3, 4)
# Points of tp whose statistics give no Gamma distribution (NaN, as in bins without wet days; a mean at the threshold),
# and of ssrd in polar night (climatology below the threshold of the night rule).
TP_NAN, TP_AT_THRESHOLD, SSRD_NIGHT = (2, 0), (2, 1), (0, 2)


def to_toml(settings: dict) -> str:
  """TOML of flat settings: scalars, lists (of scalars or of tables, written inline) and tables of them (enough for
  the download and graph-statistics configs)."""

  def value(item) -> str:
    if isinstance(item, bool):
      return str(item).lower()
    if isinstance(item, str):
      return f'"{item}"'
    if isinstance(item, dict):
      return "{" + ", ".join(f'"{name}" = {value(element)}' for name, element in item.items()) + "}"
    if isinstance(item, (list, tuple)):
      return "[" + ", ".join(value(element) for element in item) + "]"
    return str(item)

  lines = [f"{key} = {value(item)}" for key, item in settings.items() if not isinstance(item, dict)]
  for key, table in settings.items():
    if isinstance(table, dict):
      lines += [f"[{key}]", *(f'"{name}" = {value(item)}' for name, item in table.items())]
  return "\n".join(lines) + "\n"


@pytest.fixture(scope="session")
def inputs() -> tuple[xr.Dataset, xr.Dataset, xr.Dataset, xr.Dataset]:
  """Dataset, 365-day climatology, anomaly_std and probabilities, around February 29 of a leap year, shaped like the
  published ones.

  Missing values are outside the sea only (sea fraction 0): a land column, and land below the first level at another
  point; one cell is partly sea. Static fields (depth 0 on land, lsm, cell areas and sea volumes) have no time
  dimension, the grid has bounds, siconc has no statistics (unused), and zos has a zero anomaly_std on one day at two
  points. Precipitation (tp) has dry days, some below the 1 mm threshold, statistics over the wet days (NaN at one
  point, a mean at the threshold at another) and the probability of a wet day; shortwave radiation (ssrd) is in polar
  night at one point.
  """
  rng = np.random.default_rng(0)
  time = pd.date_range("2020-02-20", "2020-03-05", freq="D")
  # A regular global grid (latitudes from -90 + 45/2 to 90 - 45/2), as the loss latitude weights expect.
  coords = {
    "depth": np.array([0.5, 10.0, 100.0]),
    "lat": np.linspace(-67.5, 67.5, LAT),
    "lon": np.linspace(0, 288, LON),
  }
  land = np.zeros((DEPTH, LAT, LON), dtype=bool)
  land[1:, 0, 0] = True
  land[:, LAND_COLUMN[0], LAND_COLUMN[1]] = True

  def fields(num_days: int, offset: float, scale: float) -> dict[str, tuple]:
    thetao = offset + scale * rng.random((num_days, DEPTH, LAT, LON))
    thetao[:, land] = np.nan
    zos = offset + scale * rng.random((num_days, LAT, LON))
    zos[:, land[0]] = np.nan
    return {"thetao": (("time", "depth", "lat", "lon"), thetao), "zos": (("time", "lat", "lon"), zos)}

  bounds = {
    name: ((name, "bnds"), np.stack([values - step / 2, values + step / 2], axis=-1))
    for name, values, step in (("lat", coords["lat"], 45.0), ("lon", coords["lon"], 72.0))
  }
  depth_edges = np.array([0.0, 1.0, 20.0, 200.0])
  bounds["depth"] = (("depth", "bnds"), np.stack([depth_edges[:-1], depth_edges[1:]], axis=-1))
  dataset = xr.Dataset(
    fields(len(time), 10.0, 5.0),
    coords={"time": time, **coords, **{f"{name}_bnds": value for name, value in bounds.items()}},
  )
  seafrac = np.where(land, 0.0, 1.0).astype(np.float32)
  seafrac[0, 1, 1] = 0.4
  dataset["seafrac"] = (("depth", "lat", "lon"), seafrac)
  dataset["deptho"] = (("lat", "lon"), np.where(land[0], 0.0, rng.uniform(100.0, 5000.0, (LAT, LON))))
  dataset["lsm"] = (("lat", "lon"), rng.random((LAT, LON)))
  areacello = np.broadcast_to(1e10 * np.cos(np.deg2rad(coords["lat"]))[:, None], (LAT, LON)).copy()
  dataset["areacello"] = (("lat", "lon"), areacello)
  dataset["volcello"] = (("depth", "lat", "lon"), seafrac * np.diff(depth_edges)[:, None, None] * areacello)
  dataset["siconc"] = (("time", "lat", "lon"), rng.random((len(time), LAT, LON)))
  climatology = xr.Dataset(fields(365, 10.0, 5.0), coords={"time": np.arange(365), **coords})
  anomaly_std = xr.Dataset(fields(365, 0.5, 1.0), coords={"time": np.arange(365), **coords})
  surface = ("time", "lat", "lon")
  # Precipitation in m: no rain on about 40 % of the days, light rain below 1 mm on some, Gamma-distributed amounts.
  tp = rng.gamma(0.7, 0.006, (len(time), LAT, LON)) * (rng.random((len(time), LAT, LON)) < 0.6)
  dataset["tp"] = (surface, tp)
  climatology["tp"] = (surface, rng.uniform(0.003, 0.012, (365, LAT, LON)))
  anomaly_std["tp"] = (surface, rng.uniform(0.002, 0.01, (365, LAT, LON)))
  climatology["tp"][(slice(None), *TP_NAN)] = np.nan
  anomaly_std["tp"][(slice(None), *TP_NAN)] = np.nan
  climatology["tp"][(slice(None), *TP_AT_THRESHOLD)] = HURDLE["tp"]
  probability = xr.Dataset(
    {"wet_day": (surface, rng.uniform(0.0, 1.0, (365, LAT, LON)))}, coords={"time": np.arange(365), **coords}
  )
  # Shortwave radiation in J m-2; at one point the sun stays down (numerical noise in the values and statistics).
  ssrd = rng.uniform(1e6, 2e7, (len(time), LAT, LON))
  ssrd[(slice(None), *SSRD_NIGHT)] = rng.uniform(0.0, 1.0, len(time))
  dataset["ssrd"] = (surface, ssrd)
  climatology["ssrd"] = (surface, rng.uniform(1e6, 2e7, (365, LAT, LON)))
  anomaly_std["ssrd"] = (surface, rng.uniform(1e5, 1e6, (365, LAT, LON)))
  climatology["ssrd"][(slice(None), *SSRD_NIGHT)] = 0.5
  anomaly_std["ssrd"][(slice(None), *SSRD_NIGHT)] = 0.3
  # 2020-03-01 uses climatology day 59: a zero anomaly_std where the value equals the climatology, and where not.
  day = time.get_loc(pd.Timestamp("2020-03-01"))
  for point in (ZOS_EQUAL, ZOS_UNEQUAL):
    anomaly_std["zos"][(59, *point)] = 0.0
  dataset["zos"][(day, *ZOS_EQUAL)] = climatology["zos"][(59, *ZOS_EQUAL)]
  return dataset, climatology, anomaly_std, probability


def _write_repository(path: pathlib.Path, groups: dict[str | None, xr.Dataset], message: str = "inputs") -> str:
  """Write datasets into the groups of a new local Icechunk repository (None: the root) in one commit; return its
  snapshot id."""
  import icechunk

  repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
  session = repository.writable_session("main")
  for group, data in groups.items():
    data.to_zarr(session.store, group=group, zarr_format=3, consolidated=False, mode="a" if group else "w")
  return session.commit(message)


@pytest.fixture(scope="session")
def write_repository():
  """Write datasets into the groups of a new local Icechunk repository; return the snapshot id."""
  return _write_repository


@pytest.fixture(scope="session")
def input_paths(inputs, tmp_path_factory) -> tuple[str, str]:
  """The inputs as local Icechunk repositories, as published: the dataset at the root of one, the climatology,
  anomaly_std and probabilities as groups of the statistics repository, one Zarr chunk per day and level."""

  def per_day_and_level(data: xr.Dataset) -> xr.Dataset:
    data = data.copy()
    for values in data.data_vars.values():
      values.encoding["chunks"] = tuple(1 if dim in ("time", "depth") else size for dim, size in values.sizes.items())
    return data

  dataset, climatology, anomaly_std, probability = (per_day_and_level(data) for data in inputs)
  root = tmp_path_factory.mktemp("inputs")
  _write_repository(root / "dataset", {None: dataset})
  statistics: dict[str | None, xr.Dataset] = {
    "climatology": climatology,
    "anomaly_std": anomaly_std,
    "probability": probability,
  }
  _write_repository(root / "statistics", statistics)
  return str(root / "dataset"), str(root / "statistics")


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> pathlib.Path:
  """The data directory of the settings' paths, for settings read without the moby-dick group (MOBYDICK_DATA_DIR)."""
  directory = tmp_path / "data"
  monkeypatch.setenv("MOBYDICK_DATA_DIR", str(directory))
  return directory


@pytest.fixture
def output_path(tmp_path) -> pathlib.Path:
  return tmp_path / "standardized.zarr"


@pytest.fixture
def download_settings() -> dict:
  """Download settings matching the synthetic inputs (variables, masks, unnormalized variables and encodings)."""
  return {
    "variables": list(VARIABLES),
    "masks": {k: list(v) for k, v in MASKS.items()},
    "unnormalized": list(UNNORMALIZED),
    "hurdle": dict(HURDLE),
    "zero_below_climatology": dict(ZERO_BELOW_CLIMATOLOGY),
    "toa": dict(TOA),
  }


@pytest.fixture
def special_points() -> dict:
  """Points of the synthetic inputs exercising the rules (zos on 2020-03-01, the land column, the statistics of tp
  without a distribution, ssrd in polar night)."""
  return {
    "zos_equal": ZOS_EQUAL,
    "zos_unequal": ZOS_UNEQUAL,
    "land_column": LAND_COLUMN,
    "tp_nan": TP_NAN,
    "tp_at_threshold": TP_AT_THRESHOLD,
    "ssrd_night": SSRD_NIGHT,
  }


@pytest.fixture
def write_config(tmp_path):
  """Write settings to a TOML file and return its path."""

  def write(settings: dict, name: str = "configs.toml") -> pathlib.Path:
    path = tmp_path / name
    path.write_text(to_toml(settings))
    return path

  return write


def _climatology_day(date: pd.Timestamp) -> int:
  """Zero-based day of a 365-day climatology: February 29 reuses February 28, later leap-year days shift back."""
  if date.is_leap_year and (date.month, date.day) >= (2, 29):
    return date.dayofyear - 1 - 1
  return date.dayofyear - 1


def _inside(dataset: xr.Dataset, name: str) -> xr.DataArray | None:
  for mask_name, names in MASKS.items():
    if name in names:
      mask = dataset[mask_name] > 0
      return mask if "depth" in dataset[name].dims else mask.isel(depth=0, drop=True)
  return None


@pytest.fixture(scope="session")
def reference(inputs) -> xr.Dataset:
  """Standardized anomalies of the inputs, computed directly by the rules (absolute time, no batch dimension)."""
  import scipy.stats

  from mobydick.data import solar_radiation

  dataset, climatology, anomaly_std, probability = inputs
  days = [_climatology_day(date) for date in dataset.indexes["time"]]
  result = {}
  for name in VARIABLES:
    values = dataset[name]
    inside = _inside(dataset, name)
    if name in HURDLE:
      # The normal score of the Gamma distribution with the moments of the wet days' excess, by its CDF or survival
      # function (finite in this data).
      threshold, x = HURDLE[name], values.values
      m = climatology[name].isel(time=days).values - threshold
      std = anomaly_std[name].isel(time=days).values
      wet = x >= threshold
      with np.errstate(invalid="ignore", divide="ignore"):
        shape, scale = (m / std) ** 2, std**2 / m
        cdf = scipy.stats.gamma.cdf(x - threshold, shape, scale=scale)
        sf = scipy.stats.gamma.sf(x - threshold, shape, scale=scale)
        score = np.where(cdf < 0.5, scipy.stats.norm.ppf(cdf), scipy.stats.norm.isf(sf))
      score = np.where(wet & (m > 0) & (std > 0), score, 0.0)
      result[name] = values.copy(data=score).astype(np.float32)
      result[f"{name}_wet"] = values.copy(data=wet - probability["wet_day"].isel(time=days).values).astype(np.float32)
      continue
    if name in UNNORMALIZED:
      pass
    elif "time" not in values.dims:
      if np.issubdtype(values.dtype, np.floating):
        valid = values if inside is None else values.where(inside)
        values = (values - valid.min()) / (valid.max() - valid.min())
    else:
      # Floor: smallest positive anomaly_std inside the mask, per level, over the 365 days.
      positive = anomaly_std[name].where(anomaly_std[name] > 0)
      positive = positive if inside is None else positive.where(inside)
      floor = positive.min([dim for dim in positive.dims if dim != "depth"])
      mean = climatology[name].isel(time=days).values
      std = anomaly_std[name].isel(time=days)
      x = values.values
      z = (x - mean) / np.maximum(std, floor).values
      equal = np.abs(x - mean) <= 4 * np.finfo(np.float32).eps * np.maximum(np.abs(x), np.abs(mean))
      z = np.where(equal, 0.0, z)
      if name in ZERO_BELOW_CLIMATOLOGY:
        z = np.where(mean < ZERO_BELOW_CLIMATOLOGY[name], 0.0, z)
      values = values.copy(data=z)
    if inside is not None:
      values = values.where(inside, 0.0)
    result[name] = values.astype(np.float32)
  # The daily sum after each day's 00:00, with the downloader's 96 bins.
  toa = solar_radiation.get_toa_incident_solar_radiation(
    dataset.indexes["time"],
    dataset["lat"].values,
    dataset["lon"].values,
    integration_period="1D",
    num_integration_bins=96,
    use_jit=True,
    forward=True,
  )
  result[TOA_NAME] = xr.DataArray(
    (np.asarray(toa, np.float64) / TOA_SCALE).astype(np.float32),
    dims=("time", "lat", "lon"),
    coords=dataset["zos"].coords,
  )
  return xr.Dataset(result, coords=dataset.coords)


@pytest.fixture(scope="session")
def standardized_path(input_paths, tmp_path_factory) -> str:
  """The inputs standardized by moby-dick standardize."""
  from click.testing import CliRunner

  from mobydick.data.commands import standardize

  root = tmp_path_factory.mktemp("standardized")
  config = root / "download.toml"
  config.write_text(to_toml(DOWNLOAD_SETTINGS))
  path = root / "standardized.zarr"
  result = CliRunner().invoke(standardize, [*input_paths, str(path), "--config", str(config), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture(scope="session")
def local_copy_path(input_paths, tmp_path_factory) -> str:
  """The local copy of the dataset written by moby-dick download."""
  from click.testing import CliRunner

  from mobydick.data.commands import download

  path = tmp_path_factory.mktemp("copy") / "dataset.zarr"
  result = CliRunner().invoke(download, [input_paths[0], str(path), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture(scope="session")
def mask_path(local_copy_path, tmp_path_factory) -> str:
  """The surface mask of the local copy written by moby-dick compute-mask."""
  from click.testing import CliRunner

  from mobydick.data.commands import compute_mask

  path = tmp_path_factory.mktemp("mask") / "mask"
  result = CliRunner().invoke(compute_mask, [local_copy_path, str(path), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture
def training_configs(standardized_path) -> "TrainingConfig":
  """The full training config, with the synthetic store and its variables."""
  from mobydick.config import read_configs
  from mobydick.training.config import TrainingConfig

  configs = read_configs(pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml")
  configs["dataset"] = {"path": standardized_path, "io_threads": 2}
  configs["task"].update(
    # Static fields are inputs, as in the shipped configs.
    input_variables=["thetao", "zos", "deptho", "seafrac", "lsm", "year_progress_sin", "year_progress_cos"],
    target_variables=["thetao", "zos"],
    forcing_variables=["year_progress_sin", "year_progress_cos"],
    # Zero-based depth positions in a non-sorted order, to check that the order is kept.
    levels=[2, 0],
  )
  configs["grain_dataset"]["train_end"] = "2020-03-01"
  configs["grain_dataset"].pop("validation_end")
  return TrainingConfig.model_validate(configs)


@pytest.fixture
def tendency_std_path(standardized_path, tmp_path) -> str:
  """tendency_std of the synthetic store, written by moby-dick compute-tendency-std."""
  from click.testing import CliRunner

  from mobydick.data.commands import compute_tendency_std

  output = tmp_path / "tendency_std"
  result = CliRunner().invoke(compute_tendency_std, [standardized_path, str(output), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(output)


@dataclasses.dataclass(frozen=True)
class TinyModel:
  """A tiny Leviathan task on a coarse grid and the 42-vertex icosahedral multi-mesh, with a batch of random data."""

  lat: np.ndarray
  lon: np.ndarray
  task: object
  settings: object
  mesh_data: "MeshData"
  batch_size: int
  batch: tuple[xr.Dataset, xr.Dataset, xr.Dataset]
  mask: xr.DataArray

  def graphs(self, mask: np.ndarray | None = None):
    """The graphs of the model on the grid with `mask` (every point by default) and the mesh, as in a graph store."""
    from mobydick.geometry.grid import Grid
    from mobydick.graphs import model_graphs

    mask = np.ones((self.lat.size, self.lon.size), bool) if mask is None else mask
    return model_graphs.build([self.mesh_data], Grid(lat=self.lat, lon=self.lon, mask=mask), 0.6, 1.5)

  def leviathan(self, scan: bool = False, mask: np.ndarray | None = None, **options):
    from mobydick.leviathan.model import Leviathan

    return Leviathan(
      _settings=self.settings,
      _task=self.task,
      _graphs=self.graphs(mask),
      _scan=scan,
      **options,
    )


@pytest.fixture(scope="session")
def tiny_model() -> TinyModel:
  """Inputs `zos`, targets `zos`, forcings `2t` over a batch of 8, a loss mask with land at the northernmost row."""
  from mobydick.graphs import icosahedral
  from mobydick.leviathan.config import LeviathanConfig
  from mobydick.task import Task

  lat, lon, batch_size = np.arange(-75.0, 90.0, 30.0), np.arange(0.0, 360.0, 45.0), 8
  rng = np.random.default_rng(0)

  def field(day: int) -> xr.DataArray:
    return xr.DataArray(
      rng.normal(size=(batch_size, 1, lat.size, lon.size)).astype(np.float32),
      dims=("batch", "time", "lat", "lon"),
      coords={"time": np.array([day], dtype="timedelta64[D]"), "lat": lat, "lon": lon},
    )

  ocean = np.broadcast_to(lat[:, None] < 70.0, (lat.size, lon.size))
  return TinyModel(
    lat=lat,
    lon=lon,
    task=Task(
      input_variables=("zos",), target_variables=("zos",), forcing_variables=("2t",), levels=(0,), input_duration="1D"
    ),
    settings=LeviathanConfig(latent_size=4, gnn_msg_steps=1, hidden_layers=1),
    mesh_data=icosahedral.get_multi_mesh_data(1),
    batch_size=batch_size,
    batch=(xr.Dataset({"zos": field(0)}), xr.Dataset({"zos": field(1)}), xr.Dataset({"2t": field(1)})),
    mask=xr.DataArray(ocean, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}),
  )
