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
"""The mesh commands that need no mesh generator (no gmsh or seamsh): the icosahedral multi-mesh and the hierarchy
files. `moby-dick make-ocean-mesh` is in `mobydick.meshing` (the `mesh` extra)."""

import logging
import pathlib
from collections.abc import Mapping, Sequence

import click
import numpy as np

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.data.pipeline import Grid, get_grid
from mobydick.graphs import icosahedral as icosahedral_mesh
from mobydick.graphs import model_graphs
from mobydick.graphs.graph_file import write_graph_file
from mobydick.graphs.mesh import MeshData
from mobydick.meshing.config import GraphConfig, IcosahedralMeshConfig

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
  type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
)
@click.option(
  "--overwrite/--no-overwrite",
  help="Whether to overwrite existing outputs",
  default=False,
  is_flag=True,
)
@options.LOG_LEVEL_OPTION
def make_icosahedral_mesh(
  config_path: pathlib.Path,
  output_path: pathlib.Path,
  overwrite: bool = False,
  log_level: str = "info",
):
  """Write the icosahedral multi-mesh of CONFIG_PATH (experimental), on the WGS84 ellipsoid, with the grid of its mask
  and the graphs between them, to OUTPUT_PATH, a graph file (NetCDF-4, e.g. .nc).

  The mesh has the finest triangles, the edges of all levels as the processor's edges and the mesh size (the longest
  edge of the finest mesh); the file can be used as the graphs of a training configuration.
  """
  options.configure_logging(log_level)
  configs = read_configs(config_path, schema=IcosahedralMeshConfig)
  if output_path.exists() and not overwrite:
    raise click.ClickException(f"{output_path} exists: pass --overwrite to replace it")
  logger.info(f"Using settings: {configs!r}")
  grid = read_grid(configs.graph)
  mesh_data = icosahedral_mesh.get_multi_mesh_data(
    configs.splits,
    description=[configs.description] if configs.description else None,
    license=[configs.license] if configs.license else None,
  )
  write_graphs(output_path, [mesh_data], grid, configs.graph)


def read_grid(configs: GraphConfig) -> Grid:
  """The grid of the mask of the graph settings (read before meshing: a missing mask fails early)."""
  logger.info(f"Reading the mask {configs.mask}")
  return get_grid(configs.mask)


def write_graphs(
  output_path: pathlib.Path,
  meshes: Sequence[MeshData],
  grid: Grid,
  configs: GraphConfig,
  size_fields: Sequence[Mapping[str, np.ndarray] | None] | None = None,
) -> None:
  """Build the graphs of a model on `grid` and `meshes` (finest first) and write them, with the meshes' size fields,
  to the graph file `output_path`."""
  graphs = model_graphs.build(
    meshes, grid, configs.radius_query_fraction_edge_length, configs.decoder_circumradius_factor
  )
  write_graph_file(output_path, graphs, size_fields)
