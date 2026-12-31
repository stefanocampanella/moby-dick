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
"""Graph stores: the grid, the meshes and every graph of a model (`model_graphs.ModelGraphs`), in a Zarr v3 directory
with consolidated metadata, one group per node set or graph, read and written with xarray's DataTree.

- root attributes: `levels` (the number of meshes), `radius_query_fraction_edge_length` (of the encoders) and
  `decoder_circumradius_factor` (of the decoders), and which dataset the mask was made from, where the mask says it
  (`input_dataset`, `input_dataset_snapshot`);
- `/grid`: coordinates `lat`, `lon` and the boolean `mask` (lat, lon), whose unmasked points are the grid nodes
  (row-major);
- `/mesh<l>`, l = 0 the finest: `vertices` [node, 3] (WGS84 Earth-centred, metres), `faces` [face, 3], `edges`
  [edge, 2] (the processor's directed edges, sender first; `write_graphs` sorts them by receiver and numbers
  neighbouring nodes close to each other), `mesh_size` and `size_<field>` per size field (metres, at the nodes),
  attributes `description` and `license`;
- `/grid_to_mesh0`, `/mesh<l-1>_to_mesh<l>`: the encoders, `senders` and `receivers` [edge];
- `/mesh0_to_grid`, `/mesh<l>_to_mesh<l-1>`: the decoders, `senders`, `receivers` and `weights` [edge].
Indices start at 0. Every array is one chunk (graphs are read whole), compressed with Blosc (zstd, byte shuffling).
"""

import json
import logging
import pathlib
import shutil
from collections.abc import Mapping, Sequence

import numpy as np
import pyproj
import xarray as xr
from zarr.codecs import BloscCodec

from mobydick.geometry.gis import cartesian_crs
from mobydick.geometry.grid import Grid
from mobydick.graphs import model_graphs
from mobydick.graphs.config import GraphConfig
from mobydick.graphs.mesh import MeshData, MeshGraph, nearby_node_order, reorder_nodes
from mobydick.graphs.model_graphs import Bipartite, ModelGraphs

logger = logging.getLogger(__name__)

_COMPRESSOR = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")


def _level_name(level: int) -> str:
  return "grid" if level < 0 else f"mesh{level}"


def _encoder_name(level: int) -> str:
  return f"{_level_name(level - 1)}_to_{_level_name(level)}"


def _decoder_name(level: int) -> str:
  return f"{_level_name(level)}_to_{_level_name(level - 1)}"


def _mesh_dataset(mesh: MeshData, level: int, size_fields: Mapping[str, np.ndarray] | None) -> xr.Dataset:
  graph = mesh.mesh_graph
  if pyproj.CRS(graph.spatial_reference_system) != pyproj.CRS(cartesian_crs.to_wkt()):
    raise ValueError(
      f"Mesh of level {level}: graph stores hold Earth-centred WGS84 coordinates (metres), not "
      f"{pyproj.CRS(graph.spatial_reference_system).name}"
    )
  variables: dict[str, tuple] = {
    "vertices": (("node", "axis"), np.asarray(graph.vertices, np.float64)),
    "faces": (("face", "corner"), np.asarray(graph.faces, np.int32)),
    "edges": (("edge", "end"), np.stack([np.asarray(e) for e in graph.edges], axis=1).astype(np.int32)),
  }
  if mesh.mesh_size is not None:
    variables["mesh_size"] = ("node", np.asarray(mesh.mesh_size, np.float64))
  for field, values in (size_fields or {}).items():
    variables[f"size_{field}"] = ("node", np.asarray(values, np.float64))
  texts = {key: "\n".join(value) for key, value in (("description", mesh.description), ("license", mesh.license))}
  return xr.Dataset(variables, attrs={key: value for key, value in texts.items() if value})


def _bipartite_dataset(graph: Bipartite) -> xr.Dataset:
  variables = {
    "senders": ("edge", np.asarray(graph.senders, np.int32)),
    "receivers": ("edge", np.asarray(graph.receivers, np.int32)),
  }
  if graph.weights is not None:
    variables["weights"] = ("edge", np.asarray(graph.weights, np.float32))
  return xr.Dataset(variables)


def is_graph_store(path: pathlib.Path | str) -> bool:
  """Whether path is a directory written by `write_graph_store` (a Zarr group with the root attribute `levels`)."""
  metadata = pathlib.Path(path) / "zarr.json"
  return metadata.is_file() and "levels" in json.loads(metadata.read_text()).get("attributes", {})


def check_output(path: pathlib.Path | str, overwrite: bool = False) -> None:
  """Fail if path exists, unless overwrite is given and it is a graph store (which writing deletes, with everything in
  it): a mistyped output must not delete another directory."""
  path = pathlib.Path(path)
  if path.exists() or path.is_symlink():
    if not overwrite:
      raise FileExistsError(f"{path} exists: pass --overwrite to replace it")
    if not is_graph_store(path):
      raise FileExistsError(f"{path} exists and is not a graph store: it is not replaced")


def write_graph_store(
  path: pathlib.Path | str,
  graphs: ModelGraphs,
  size_fields: Sequence[Mapping[str, np.ndarray] | None] | None = None,
  *,
  grid_source: Mapping[str, str] | None = None,
  overwrite: bool = False,
) -> None:
  """Write the graphs of a model, with the size fields of each mesh (by name, at its nodes) and the source of the grid's mask
  (`geometry.grid.get_grid_source`), to the graph store path (an existing one is replaced with overwrite, see
  `check_output`)."""
  size_fields = size_fields or [None] * graphs.num_levels
  groups = {
    "/": xr.Dataset(
      attrs={
        **(grid_source or {}),
        "levels": np.int32(graphs.num_levels),
        "radius_query_fraction_edge_length": graphs.radius_query_fraction_edge_length,
        "decoder_circumradius_factor": graphs.decoder_circumradius_factor,
      }
    ),
    "grid": xr.Dataset(
      {"mask": (("lat", "lon"), np.asarray(graphs.grid.mask, bool))},
      coords={"lat": np.asarray(graphs.grid.lat), "lon": np.asarray(graphs.grid.lon)},
    ),
  }
  for level, (mesh, fields) in enumerate(zip(graphs.meshes, size_fields, strict=True)):
    groups[_level_name(level)] = _mesh_dataset(mesh, level, fields)
    groups[_encoder_name(level)] = _bipartite_dataset(graphs.encoders[level])
    groups[_decoder_name(level)] = _bipartite_dataset(graphs.decoders[level])
  # Empty arrays keep zarr's default chunks.
  encoding = {
    f"/{group.lstrip('/')}": {
      name: {"compressors": [_COMPRESSOR], **({"chunks": variable.shape} if variable.size else {})}
      for name, variable in dataset.variables.items()
    }
    for group, dataset in groups.items()
  }
  path = pathlib.Path(path)
  check_output(path, overwrite)
  # A link to a graph store is replaced by the new store, its target kept.
  if path.is_symlink():
    path.unlink()
  elif path.exists():
    shutil.rmtree(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  logger.info(f"Writing the graphs of {graphs.num_levels} mesh(es) to {path}")
  xr.DataTree.from_dict(groups).to_zarr(path, mode="w-", zarr_format=3, consolidated=True, encoding=encoding)


def _strings(value: object) -> list[str]:
  return [value] if isinstance(value, str) else []


def read_graph_store(path: pathlib.Path | str) -> ModelGraphs:
  """The graphs of a model, as written by `write_graph_store` (the size fields other than the mesh size are read with
  `read_size_fields`)."""
  logger.info(f"Reading the graphs of {path}")
  with xr.open_datatree(path, engine="zarr", consolidated=True) as tree:
    levels = int(tree.attrs["levels"])
    grid = tree["grid"].dataset
    meshes, encoders, decoders = [], [], []
    for level in range(levels):
      mesh = tree[_level_name(level)].dataset
      edges = mesh["edges"].values.astype(np.int64)
      meshes.append(
        MeshData(
          mesh_graph=MeshGraph(
            vertices=mesh["vertices"].values,
            faces=mesh["faces"].values.astype(np.int64),
            edges=(edges[:, 0], edges[:, 1]),
          ),
          mesh_size=mesh["mesh_size"].values if "mesh_size" in mesh else None,
          description=_strings(mesh.attrs.get("description")),
          license=_strings(mesh.attrs.get("license")),
        )
      )
      for name, graphs in ((_encoder_name(level), encoders), (_decoder_name(level), decoders)):
        dataset = tree[name].dataset
        graphs.append(
          Bipartite(
            senders=dataset["senders"].values.astype(np.int64),
            receivers=dataset["receivers"].values.astype(np.int64),
            weights=dataset["weights"].values if "weights" in dataset else None,
          )
        )
    model_graphs = ModelGraphs(
      grid=Grid(lat=grid["lat"].values, lon=grid["lon"].values, mask=grid["mask"].values.astype(bool)),
      meshes=meshes,
      encoders=encoders,
      decoders=decoders,
      radius_query_fraction_edge_length=float(tree.attrs["radius_query_fraction_edge_length"]),
      decoder_circumradius_factor=float(tree.attrs["decoder_circumradius_factor"]),
    )
  for level, mesh in enumerate(meshes):
    logger.info(
      f"mesh{level}: {len(mesh.mesh_graph.vertices):,} vertices, {len(mesh.mesh_graph.edges[0]):,} processor edges, "
      f"{len(encoders[level].senders):,} encoder and {len(decoders[level].senders):,} decoder edges"
    )
  return model_graphs


def read_size_fields(path: pathlib.Path | str, level: int = 0) -> dict[str, np.ndarray]:
  """The size fields of mesh `level` at its nodes, by field name (metres)."""
  with xr.open_datatree(path, engine="zarr", consolidated=True) as tree:
    mesh = tree[_level_name(level)].dataset
    return {str(name)[len("size_") :]: mesh[name].values for name in mesh.data_vars if str(name).startswith("size_")}


def write_graphs(
  output_path: pathlib.Path,
  meshes: Sequence[MeshData],
  grid: Grid,
  configs: GraphConfig,
  size_fields: Sequence[Mapping[str, np.ndarray] | None] | None = None,
  *,
  grid_source: Mapping[str, str] | None = None,
  overwrite: bool = False,
) -> ModelGraphs:
  """Build the graphs of a model on `grid` and `meshes` (finest first) and write them, with the meshes' size fields
  and the source of the grid's mask, to the graph store `output_path` (replaced with overwrite). The nodes of each mesh are renumbered so that neighbours
  are close in memory, and the edges sorted by receiver: a model reads them faster. Returns the graphs as written."""
  orders = [nearby_node_order(mesh.mesh_graph) for mesh in meshes]
  meshes = [reorder_nodes(mesh, order) for mesh, order in zip(meshes, orders, strict=True)]
  size_fields = [
    {name: np.asarray(values)[order] for name, values in (fields or {}).items()}
    for fields, order in zip(size_fields or [None] * len(meshes), orders, strict=True)
  ]
  graphs = model_graphs.build(
    meshes, grid, configs.radius_query_fraction_edge_length, configs.decoder_circumradius_factor
  )
  write_graph_store(output_path, graphs, size_fields, grid_source=grid_source, overwrite=overwrite)
  return graphs
