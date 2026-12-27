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
"""The command moby-dick graph-statistics."""

import logging
import pathlib

import click
from rich.console import Console

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.graph_statistics.compute import compute
from mobydick.graph_statistics.config import GraphStatisticsConfig, RegionsConfig, undefined_regions
from mobydick.graph_statistics.report import print_summary, write_json
from mobydick.graphs.graph_store import read_graph_store

logger = logging.getLogger(__name__)


def read_settings(
  config_path: pathlib.Path, regions_path: pathlib.Path, overrides: tuple[str, ...] = ()
) -> tuple[GraphStatisticsConfig, RegionsConfig]:
  """The settings (with the `--set` overrides) and the regions, checking that every basin connection names regions of the regions file."""
  config = read_configs(config_path, schema=GraphStatisticsConfig, overrides=overrides)
  regions = read_configs(regions_path, schema=RegionsConfig)
  if missing := undefined_regions(config, regions):
    raise click.ClickException(f"Basin connections of {config_path} refer to regions not in {regions_path}: {missing}")
  return config, regions


@click.command("graph-statistics")
@click.argument("config_path", type=click.Path(path_type=pathlib.Path, exists=True, dir_okay=False))
@click.argument("regions_path", type=click.Path(path_type=pathlib.Path, exists=True, dir_okay=False))
@click.option(
  "--json",
  "json_path",
  type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
  help="Also write the values of the tables, with their descriptions, to this JSON file",
)
@click.option(
  "--overwrite/--no-overwrite", default=False, help="Whether to overwrite an existing JSON file", is_flag=True
)
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def graph_statistics_command(
  config_path: pathlib.Path,
  regions_path: pathlib.Path,
  json_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Statistics of the graphs of the model described by CONFIG_PATH: its graph store (written by moby-dick
  make-ocean-mesh or make-icosahedral-mesh: grid, meshes and graphs) with the message passing steps of each mesh, and
  the settings of the statistics. REGIONS_PATH holds the ocean regions that the basin connections of CONFIG_PATH name.
  Prints summary tables, and with --json writes their values, with descriptions, to a JSON file."""
  options.configure_logging(log_level)
  config, regions_config = read_settings(config_path, regions_path, overrides)
  if json_path is not None and json_path.exists() and not overwrite:
    raise click.ClickException(f"{json_path} exists: pass --overwrite to replace it")
  logger.info(f"Using settings: {config!r}")
  model_graphs = read_graph_store(config.graph)
  results = compute(model_graphs, config, regions_config)
  if json_path is not None:
    # The JSON first: the results are kept even if printing fails.
    write_json(json_path, results, config, regions_path, model_graphs)
  print_summary(results, Console())
