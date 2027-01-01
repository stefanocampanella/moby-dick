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
"""Shared fixtures: a small synthetic dataset shaped like the ocean dataset, and the stores the commands make of it."""

import copy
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
# Settings of the training store matching the synthetic dataset (as configs/data/training_store.toml does for the real
# one): the sea fraction as the mask, the geometry written as it is, and the TOA incident solar radiation.
MASKS = {"seafrac": ["thetao", "zos", "deptho"]}
UNNORMALIZED = ["seafrac", "areacello", "volcello"]
TOA_NAME, TOA_SCALE = "toa_incident_solar_radiation", 1361.0 * 86400.0
TOA = {"name": TOA_NAME, "scale": TOA_SCALE}
STORE_SETTINGS = {"masks": MASKS, "unnormalized": UNNORMALIZED, "toa": TOA}
# The climatology of so short a record: a mean, and a trend for zos; precipitation wet from 1 mm.
CLIMATOLOGY_SETTINGS = {"harmonics": 0, "trend": ["zos"], "precipitation": {"window": 5, "window_scale": 2.0}}
WET = 0.001
LAND_COLUMN = (3, 4)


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
def raw() -> xr.Dataset:
  """A dataset around February 29 of a leap year, shaped like the published one.

  Missing values are outside the sea only (sea fraction 0): a land column, and land below the first level at another
  point; one cell is partly sea. Static fields (depth 0 on land, lsm, cell areas and sea volumes) have no time
  dimension, and the grid has bounds. Precipitation (tp) has dry days, some below the 1 mm threshold.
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
  surface = ("time", "lat", "lon")
  # Precipitation in m: no rain on about 40 % of the days, light rain below 1 mm on some, Gamma-distributed amounts.
  tp = rng.gamma(0.7, 0.006, (len(time), LAT, LON)) * (rng.random((len(time), LAT, LON)) < 0.6)
  dataset["tp"] = (surface, tp)
  dataset["ssrd"] = (surface, rng.uniform(1e6, 2e7, (len(time), LAT, LON)))
  return dataset


def _write_repository(path: pathlib.Path, data: xr.Dataset, message: str = "inputs") -> str:
  """Write a dataset into a new local Icechunk repository in one commit; return its snapshot id."""
  import icechunk

  repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
  session = repository.writable_session("main")
  data.to_zarr(session.store, zarr_format=3, consolidated=False, mode="w")
  return session.commit(message)


@pytest.fixture(scope="session")
def write_repository():
  """Write a dataset into a new local Icechunk repository; return the snapshot id."""
  return _write_repository


@pytest.fixture(scope="session")
def repository_path(raw, tmp_path_factory) -> str:
  """The dataset as a local Icechunk repository, as published: one Zarr chunk per day and level."""
  data = raw.copy()
  for values in data.data_vars.values():
    values.encoding["chunks"] = tuple(1 if dim in ("time", "depth") else size for dim, size in values.sizes.items())
  path = tmp_path_factory.mktemp("inputs") / "dataset"
  _write_repository(path, data)
  return str(path)


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> pathlib.Path:
  """The data directory of the settings' paths, for settings read without the moby-dick group (MOBYDICK_DATA_DIR)."""
  directory = tmp_path / "data"
  monkeypatch.setenv("MOBYDICK_DATA_DIR", str(directory))
  return directory


@pytest.fixture
def store_settings() -> dict:
  """Settings of the training store matching the synthetic dataset (masks, unnormalized variables and the TOA)."""
  return copy.deepcopy(STORE_SETTINGS)


@pytest.fixture
def write_config(tmp_path):
  """Write settings to a TOML file and return its path."""

  def write(settings: dict, name: str = "configs.toml") -> pathlib.Path:
    path = tmp_path / name
    path.write_text(to_toml(settings))
    return path

  return write


@pytest.fixture(scope="session")
def reference(raw) -> xr.Dataset:
  """The training store of the dataset, computed directly by the rules (absolute time, no batch dimension): anomalies
  from a mean, or a line for zos, fitted cell by cell; precipitation without the shrinkage of its climatology's code,
  written out day by day."""
  from mobydick.data import solar_radiation

  dataset = raw
  days = np.arange(dataset.sizes["time"], dtype=np.float64)
  # Zero-based days of a 365-day year: February 29 is February 28's.
  bins = np.array([d.dayofyear - 1 - (d.is_leap_year and (d.month, d.day) >= (2, 29)) for d in dataset.indexes["time"]])
  result = {}
  for name, values in dataset.data_vars.items():
    inside = None
    if name in MASKS["seafrac"]:
      inside = dataset["seafrac"] > 0
      inside = inside if "depth" in values.dims else inside.isel(depth=0, drop=True)
    if name == "tp":
      x = values.values
      wet = x >= WET
      logs = np.where(wet, np.log(np.maximum(x, WET) / WET), 0.0)
      area = np.cos(np.deg2rad(dataset["lat"].values))[:, None]
      global_mean = (area * logs.sum(axis=0)).sum() / (area * wet.sum(axis=0)).sum()
      yearly = (logs.sum(axis=0) + 2 * global_mean) / (wet.sum(axis=0) + 2)
      amount, indicator = np.zeros_like(x), np.zeros_like(x)
      for t, day in enumerate(bins):
        weights = np.where(abs(bins - day) <= 2, np.exp(-0.5 * ((bins - day) / 2.0) ** 2), 0.0)[:, None, None]
        log_mean = ((weights * logs).sum(axis=0) + 2 * yearly) / ((weights * wet).sum(axis=0) + 2)
        amount[t] = np.where(wet[t], logs[t] - log_mean, 0.0)
        indicator[t] = wet[t] - (weights * wet).sum(axis=0) / weights.sum()
      result["tp"] = values.copy(data=amount).astype(np.float32)
      result["tp_wet"] = values.copy(data=indicator).astype(np.float32)
      continue
    if name in UNNORMALIZED:
      pass
    elif "time" not in values.dims:
      valid = values if inside is None else values.where(inside)
      values = (values - valid.min()) / (valid.max() - valid.min())
    else:
      x = values.values.reshape(len(days), -1)
      normal = np.polyval(np.polyfit(days, np.nan_to_num(x), 1), days[:, None]) if name == "zos" else x.mean(axis=0)
      values = values.copy(data=(x - normal).reshape(values.shape))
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
def local_copy_path(repository_path, tmp_path_factory) -> str:
  """The local copy of the dataset written by moby-dick download."""
  from click.testing import CliRunner

  from mobydick.data.commands import download

  path = tmp_path_factory.mktemp("copy") / "dataset.zarr"
  result = CliRunner().invoke(download, [repository_path, str(path), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture(scope="session")
def climatology_path(local_copy_path, tmp_path_factory) -> str:
  """The climatology of the local copy written by moby-dick compute-climatology."""
  from click.testing import CliRunner

  from mobydick.data.commands import compute_climatology

  root = tmp_path_factory.mktemp("climatology")
  (root / "climatology.toml").write_text(to_toml(CLIMATOLOGY_SETTINGS))
  path = root / "climatology.zarr"
  arguments = [local_copy_path, str(path), "--config", str(root / "climatology.toml"), "--log-level", "warning"]
  result = CliRunner().invoke(compute_climatology, arguments)
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture(scope="session")
def training_store_path(local_copy_path, climatology_path, tmp_path_factory) -> str:
  """The training store written by moby-dick make-training-store."""
  from click.testing import CliRunner

  from mobydick.data.commands import make_training_store

  root = tmp_path_factory.mktemp("store")
  (root / "store.toml").write_text(to_toml(STORE_SETTINGS))
  path = root / "store.zarr"
  arguments = [local_copy_path, climatology_path, str(path), "--config", str(root / "store.toml")]
  result = CliRunner().invoke(make_training_store, [*arguments, "--log-level", "warning"])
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


@pytest.fixture(scope="session")
def scales_path(training_store_path, tmp_path_factory) -> str:
  """The scales of the training store written by moby-dick compute-scales."""
  from click.testing import CliRunner

  from mobydick.data.commands import compute_scales

  path = tmp_path_factory.mktemp("scales") / "scales"
  result = CliRunner().invoke(compute_scales, [training_store_path, str(path), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  return str(path)


@pytest.fixture
def training_configs(training_store_path, scales_path) -> "TrainingConfig":
  """The full training config, with the synthetic store and its variables."""
  from mobydick.config import read_configs
  from mobydick.training.config import TrainingConfig

  configs = read_configs(pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml")
  configs["dataset"] = {"path": training_store_path, "io_threads": 2}
  configs["normalization"]["scales"] = scales_path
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
    settings=LeviathanConfig(latent_size=4, edge_latent_size=4, gnn_msg_steps=1, hidden_layers=1),
    mesh_data=icosahedral.get_multi_mesh_data(1),
    batch_size=batch_size,
    batch=(xr.Dataset({"zos": field(0)}), xr.Dataset({"zos": field(1)}), xr.Dataset({"2t": field(1)})),
    mask=xr.DataArray(ocean, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}),
  )
