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
"""The command moby-dick make-ocean-mesh."""

import logging
import pathlib

import click

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.geometry.grid import get_grid, get_grid_source
from mobydick.graphs.graph_store import check_output
from mobydick.meshing.config import MeshGenerationConfig
from mobydick.meshing.ocean_mesh import LevelOrderError, msh_paths, write_ocean_mesh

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
  "--msh",
  "msh_path",
  type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
  default=None,
  help="Also write the triangles and their nodes (no size fields) to this file in gmsh's format, to look at them in gmsh",
)
@click.option(
  "--overwrite/--no-overwrite",
  help="Whether to replace existing outputs (OUTPUT_PATH only if it is a graph store)",
  default=False,
  is_flag=True,
)
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def make_ocean_mesh(
  config_path: pathlib.Path,
  output_path: pathlib.Path,
  msh_path: pathlib.Path | None = None,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Mesh the ocean bounded by the coastline of CONFIG_PATH, one mesh or a hierarchy (`levels`, finest first), and
  write it, with its mesh size fields, the grid of the mask of `graph` and the graphs of the model (encoders and
  decoders between consecutive levels, processors), to OUTPUT_PATH, a graph store (a Zarr directory, e.g. .zarr). With --msh and
  a hierarchy, each level goes to a file of its own, named after the level (<stem>_<name>.msh, or <stem>_level<l>.msh
  for a level without a name)."""
  options.configure_logging(log_level)
  # Invalid settings and an existing output fail before meshing.
  configs = read_configs(config_path, schema=MeshGenerationConfig, overrides=overrides)
  try:
    check_output(output_path, overwrite)
  except FileExistsError as error:
    raise click.ClickException(str(error)) from error
  for path in msh_paths(msh_path, configs.mesh_levels()) if msh_path else []:
    if path.exists() and not overwrite:
      raise click.ClickException(f"{path} exists: pass --overwrite to replace it")
  logger.info(f"Using settings: {configs!r}")
  logger.info(f"Reading the mask {configs.graph.mask}")
  grid, source = get_grid(configs.graph.mask), get_grid_source(configs.graph.mask)
  try:
    write_ocean_mesh(configs, grid, output_path, msh_path, grid_source=source, overwrite=overwrite)
  except LevelOrderError as error:
    raise click.ClickException(str(error)) from error
