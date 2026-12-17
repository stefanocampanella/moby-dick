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
"""The commands moby-dick download, download-mask and compute-tendency-std."""

import logging
import pathlib

import click

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.data.config import DownloadConfig, MaskDownloadConfig, TendencyStdConfig
from mobydick.data.download import write_mask_store, write_standardized_store, write_tendency_std_store

logger = logging.getLogger(__name__)


_CONFIG_OPTION = click.option(
  "--config",
  "config_path",
  type=click.Path(path_type=pathlib.Path, exists=True, dir_okay=False, resolve_path=True),
  help="TOML settings; defaults are used without it.",
)


_OVERWRITE_OPTION = click.option("--overwrite", is_flag=True, default=False, help="Overwrite OUTPUT if it exists.")


_OUTPUT_ARGUMENT = click.argument(
  "output_path",
  metavar="OUTPUT",
  type=click.Path(path_type=pathlib.Path, file_okay=False, resolve_path=True),
)


def _set_up[Config: (DownloadConfig, MaskDownloadConfig, TendencyStdConfig)](
  schema: type[Config],
  config_path: pathlib.Path | None,
  output_path: pathlib.Path,
  overwrite: bool,
  log_level: str,
) -> Config:
  """Configure logging, read the settings (defaults without a config file) and check the output path."""
  options.configure_logging(log_level)
  configs = schema() if config_path is None else read_configs(config_path, schema=schema)
  if output_path.exists() and not overwrite:
    raise click.ClickException(f"{output_path} exists: pass --overwrite to replace it")
  logger.info(f"Using settings: {configs!r}")
  return configs


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=str)
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.LOG_LEVEL_OPTION
def download_mask(
  dataset_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  log_level: str = "info",
):
  """Write a mask of DATASET at one depth level to OUTPUT, a local Zarr store holding one boolean DataArray.

  DATASET is a Zarr store with consolidated metadata, given as a local path or a URL (e.g. s3://bucket/path). The
  mask variable and level come from the settings (mobydick.data.config.MaskDownloadConfig).
  """
  configs = _set_up(MaskDownloadConfig, config_path, output_path, overwrite, log_level)
  write_mask_store(dataset_path, output_path, configs, overwrite)


@click.command()
@click.argument("standardized_path", metavar="STANDARDIZED", type=str)
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.LOG_LEVEL_OPTION
def compute_tendency_std(
  standardized_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  log_level: str = "info",
):
  """Write the standard deviation of the one-step differences of STANDARDIZED to OUTPUT, a local Zarr store.

  STANDARDIZED is a store written by moby-dick download, given as a local path or a URL (e.g. s3://bucket/path). The
  output (tendency_std of the training configs) normalizes the residuals predicted by the model. Settings:
  mobydick.data.config.TendencyStdConfig.
  """
  configs = _set_up(TendencyStdConfig, config_path, output_path, overwrite, log_level)
  write_tendency_std_store(standardized_path, output_path, configs, overwrite)


@click.command()
@click.argument("dataset_path", metavar="DATASET", type=str)
@click.argument("climatology_path", metavar="CLIMATOLOGY", type=str)
@click.argument("anomaly_std_path", metavar="ANOMALY_STD", type=str)
@_OUTPUT_ARGUMENT
@_CONFIG_OPTION
@_OVERWRITE_OPTION
@options.LOG_LEVEL_OPTION
def download(
  dataset_path: str,
  climatology_path: str,
  anomaly_std_path: str,
  output_path: pathlib.Path,
  config_path: pathlib.Path | None = None,
  overwrite: bool = False,
  log_level: str = "info",
):
  """Write the standardized anomalies of DATASET to OUTPUT, a local Zarr store with consolidated metadata.

  DATASET, CLIMATOLOGY and ANOMALY_STD are Zarr stores with consolidated metadata, given as local paths or URLs
  (e.g. s3://bucket/path). Settings: mobydick.data.config.DownloadConfig (Zarr v2 without a config file).
  """
  configs = _set_up(DownloadConfig, config_path, output_path, overwrite, log_level)
  write_standardized_store(dataset_path, climatology_path, anomaly_std_path, output_path, configs, overwrite)
