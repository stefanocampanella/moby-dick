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
"""The command moby-dick make-icosahedral-mesh, which needs no mesh generator (no gmsh or seamsh). `moby-dick
make-ocean-mesh` is in `mobydick.meshing.commands` (the `mesh` extra)."""

import logging
import pathlib

import click

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.geometry.grid import get_grid, get_grid_source
from mobydick.graphs import icosahedral
from mobydick.graphs.config import IcosahedralMeshConfig
from mobydick.graphs.graph_store import check_output, write_graphs

logger = logging.getLogger(__name__)


@click.command()
@click.argument(
  "config_path",
  required=True,
  type=click.Path(path_type=pathlib.Path, file_okay=True, readable=True),
)
@click.argument(
  "output_path",
  required=True,
  type=click.Path(path_type=pathlib.Path, file_okay=False, writable=True),
)
@click.option(
  "--overwrite/--no-overwrite",
  help="Whether to replace an existing graph store",
  default=False,
  is_flag=True,
)
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def make_icosahedral_mesh(
  config_path: pathlib.Path,
  output_path: pathlib.Path,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write the icosahedral multi-mesh of CONFIG_PATH (experimental), on the WGS84 ellipsoid, with the grid of its mask
  and the graphs between them, to OUTPUT_PATH, a graph store (a Zarr directory, e.g. .zarr).

  The mesh has the finest triangles, the edges of all levels as the processor's edges and the mesh size (the longest
  edge of the finest mesh); the store can be used as the graphs of a training configuration.
  """
  options.configure_logging(log_level)
  configs = read_configs(config_path, schema=IcosahedralMeshConfig, overrides=overrides)
  try:
    check_output(output_path, overwrite)
  except FileExistsError as error:
    raise click.ClickException(str(error)) from error
  logger.info(f"Using settings: {configs!r}")
  logger.info(f"Reading the mask {configs.graph.mask}")
  grid = get_grid(configs.graph.mask)
  mesh_data = icosahedral.get_multi_mesh_data(
    configs.splits,
    description=[configs.description] if configs.description else None,
    license=[configs.license] if configs.license else None,
  )
  source = get_grid_source(configs.graph.mask)
  write_graphs(output_path, [mesh_data], grid, configs.graph, grid_source=source, overwrite=overwrite)
