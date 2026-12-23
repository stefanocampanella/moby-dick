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
"""The commands that prepare the data: moby-dick download, compute-mask, compute-climatology,
make-training-store and compute-tendency-std."""

import logging
import pathlib

import click

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.data.climatology import write_climatology_store
from mobydick.data.config import ClimatologyConfig, DownloadConfig, MaskConfig, TendencyStdConfig, TrainingStoreConfig
from mobydick.data.download import write_local_copy
from mobydick.data.mask import write_mask_store
from mobydick.data.tendency_std import write_tendency_std_store
from mobydick.data.training_store import write_training_store

logger = logging.getLogger(__name__)


_CONFIG_OPTION = click.option(
  "--config",
  "config_path",
  type=click.Path(path_type=pathlib.Path, exists=True, dir_okay=False, resolve_path=True),
  help="TOML settings; defaults are used without it.",
)


_OVERWRITE_OPTION = click.option("--overwrite", is_flag=True, default=False, help="Overwrite OUTPUT if it exists.")


_DATASET_REF_OPTION = click.option(
  "--dataset-ref",
  default="main",
  show_default=True,
  help="Branch, tag or snapshot id of the DATASET repository to read.",
)


_OUTPUT_ARGUMENT = click.argument(
  "output_path",
  metavar="OUTPUT",
  type=click.Path(path_type=pathlib.Path, file_okay=False, resolve_path=True),
)


def _set_up[Config: (ClimatologyConfig, DownloadConfig, MaskConfig, TendencyStdConfig, TrainingStoreConfig)](
  schema: type[Config],
  config_path: pathlib.Path | None,
  output_path: pathlib.Path,
  inputs: tuple[str, ...],
  overwrite: bool,
  overrides: tuple[str, ...],
  log_level: str,
) -> Config:
  """Configure logging, read the settings (defaults without a config file, `--set` applied) and check that the output
  path is free, or may be replaced: it must not hold one of the (local) inputs."""
  options.configure_logging(log_level)
  configs = read_configs(config_path, schema=schema, overrides=overrides)
  if output_path.exists() and not overwrite:
    raise click.ClickException(f"{output_path} exists: pass --overwrite to replace it")
  for path in inputs:
    if "://" not in path and output_path in ((resolved := pathlib.Path(path).resolve()), *resolved.parents):
      raise click.ClickException(f"{output_path} is or contains the input {path}, which --overwrite would delete")
  for path in inputs:
    if "://" not in path and output_path in ((resolved := pathlib.Path(path).resolve()), *resolved.parents):
      raise click.ClickException(f"{output_path} is or contains the input {path}, which --overwrite would delete")
  for path in inputs:
    if "://" not in path and output_path in ((resolved := pathlib.Path(path).resolve()), *resolved.parents):
      raise click.ClickException(f"{output_path} is or contains the input {path}, which --overwrite would delete")
  logger.info(f"Using settings: {configs!r}")
  return configs


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=str)
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_DATASET_REF_OPTION
@_OVERWRITE_OPTION
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def download(
  dataset_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  dataset_ref: str = "main",
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Copy DATASET, its variables as published, to OUTPUT, a local Zarr v3 store with consolidated metadata.

  DATASET is an Icechunk repository, a local path or s3://bucket/prefix (read anonymously). The other commands compute
  the mask and the statistics from the copy. The snapshot copied and the settings are in its attributes. Settings:
  mobydick.data.config.DownloadConfig (defaults without a config file: everything).
  """
  configs = _set_up(DownloadConfig, config_path, output_path, (dataset_path,), overwrite, overrides, log_level)
  write_local_copy(dataset_path, output_path, configs, overwrite, ref=dataset_ref)


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=click.Path(exists=True, file_okay=False))
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def compute_mask(
  dataset_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write a mask of DATASET at one depth level to OUTPUT, a local Zarr store holding one boolean DataArray.

  DATASET is the local copy written by moby-dick download. The mask variable and level come from the settings
  (mobydick.data.config.MaskConfig); the snapshot of the copy is in the attributes.
  """
  configs = _set_up(MaskConfig, config_path, output_path, (dataset_path,), overwrite, overrides, log_level)
  write_mask_store(dataset_path, output_path, configs, overwrite)


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=click.Path(exists=True, file_okay=False))
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def compute_climatology(
  dataset_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write the climatology of DATASET, with its linear trend, to OUTPUT, a local Zarr store.

  DATASET is the local copy written by moby-dick download. OUTPUT holds the coefficients of a constant, a trend and
  annual harmonics fitted at each cell, and the statistics of precipitation per day of the year; the snapshot of the
  copy and the settings are in its attributes. Settings: mobydick.data.config.ClimatologyConfig.
  """
  configs = _set_up(ClimatologyConfig, config_path, output_path, (dataset_path,), overwrite, overrides, log_level)
  write_climatology_store(dataset_path, output_path, configs, overwrite)


@click.command()
@click.argument("store_path", metavar="STORE", type=click.Path(exists=True, file_okay=False))
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def compute_tendency_std(
  store_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write the standard deviation of the one-step differences of STORE to OUTPUT, a local Zarr store.

  STORE is the training store written by moby-dick make-training-store. The output (tendency_std of the training configs)
  normalizes the residuals predicted by the model and keeps the attributes of STORE (e.g. the input snapshots). Settings: mobydick.data.config.TendencyStdConfig.
  """
  configs = _set_up(TendencyStdConfig, config_path, output_path, (store_path,), overwrite, overrides, log_level)
  write_tendency_std_store(store_path, output_path, configs, overwrite)


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=click.Path(exists=True, file_okay=False))
@click.argument("climatology_path", metavar="CLIMATOLOGY", type=click.Path(exists=True, file_okay=False))
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def make_training_store(
  dataset_path: str,
  climatology_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write the store training reads, from DATASET and its CLIMATOLOGY, to OUTPUT, a local Zarr store.

  DATASET is the local copy written by moby-dick download, CLIMATOLOGY what moby-dick compute-climatology made of it. The
  variables of the setting `anomalies` are written as anomalies from the climatology and its trend, the others as they
  are (--set 'anomalies=[]': raw fields only). Settings: mobydick.data.config.TrainingStoreConfig.
  """
  configs = _set_up(
    TrainingStoreConfig, config_path, output_path, (dataset_path, climatology_path), overwrite, overrides, log_level
  )
  # The TOA radiation is computed with JAX: on the CPU whatever the environment selects (e.g. JAX_PLATFORMS=cuda
  # in a container started without GPUs, where JAX would fail instead of falling back to the CPU).
  import jax

  jax.config.update("jax_platforms", "cpu")
  write_training_store(dataset_path, climatology_path, output_path, configs, overwrite)
