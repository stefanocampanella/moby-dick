# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2024 Stefano Campanella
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
#
# select, scale and plot_data are adapted from GraphCast's demo notebook by Stefano Campanella; the
# changes are in the git history.
import dataclasses
import datetime
import math
from collections.abc import Callable, Sequence

import cartopy.crs as ccrs
import matplotlib
import matplotlib.collections as mc
import matplotlib.pyplot as plt
import numpy as np
import xarray
from matplotlib.figure import Figure

from mobydick.geometry.gis import _cartesian_wkt, cartesian_to_lat_lon, wrap_longitude
from mobydick.gnn import typed_graph
from mobydick.graphs.mesh import MeshGraph, TriangleMesh, faces_to_edges


@dataclasses.dataclass(frozen=True)
class Graph:
  """Data structure for a generic geospatial graph

  Attributes:
    vertices: spatial positions of the vertices of the graph of shape [num_vertices, num_dims].
    edges: tuple of senders, receivers nodes
    spatial_reference_system: reference system of coordinates of the vertices.
  """

  vertices: np.ndarray
  edges: tuple[np.ndarray, np.ndarray]
  spatial_reference_system: str = _cartesian_wkt


@dataclasses.dataclass(frozen=True)
class EquirectangularGraph:
  """Data structure for a geospatial graph using equirectangular coordinates,
   i.e. where vertices are stored as a (latitudes, longitudes) tuple. Useful for plotting.

  Attributes:
    vertices: tuple of (latitudes, longitudes) of the nodes, it assumes ECMWF convention (lon wrapping at 180)
    edges: tuple of senders, receivers nodes
  """

  vertices: tuple[np.ndarray, np.ndarray]
  edges: tuple[np.ndarray, np.ndarray]


def _get_undirected_edges(edges: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
  """Transforms directed edges to undirected edges by using standard ordering of vertices.

  Args:
     edges: Tuple with sender/receiver indices, each with shape [num_edges]
  Returns:
     Tuple with sender/receiver indices of vertices adjacent to undirected edges.

  """
  senders, receivers = edges
  undirected_edges = {(s, r) if s <= r else (r, s) for (s, r) in zip(senders, receivers, strict=False)}
  senders = np.array([edge[0] for edge in undirected_edges])
  receivers = np.array([edge[1] for edge in undirected_edges])
  return senders, receivers


# TODO: add and tests
def graph_to_latlon(graph: Graph, unit_sphere: bool = False) -> EquirectangularGraph:
  """Gets the graph (WGS coordinates of vertices and (undirected) edges) from a 3D graph."""

  latitudes, longitudes = cartesian_to_lat_lon(graph.vertices, unit_sphere=unit_sphere)
  longitudes = np.where(longitudes < 0, longitudes + 360, longitudes)
  # We use the convention used by graphcast coordinates are (lat, lon), in this order.
  vertices = (latitudes, longitudes)
  return EquirectangularGraph(vertices=vertices, edges=graph.edges)


# TODO: add tests
def mesh_to_latlon(mesh: TriangleMesh | MeshGraph, unit_sphere: bool = False) -> EquirectangularGraph:
  """Gets the graph (WGS coordinates of vertices and (undirected) edges) from a 3D mesh.

  Args:
     mesh: TriangleMesh or MultiMeshGraph representing a mesh.
        When mesh is a multi-mesh, it considers only edges from faces of the finest mesh.
     unit_sphere: whether the mesh is defined on a unit sphere.
  Returns:
     Tuple with vertices and undirected edges between them.
  """

  edges = _get_undirected_edges(faces_to_edges(mesh.faces))
  graph = Graph(vertices=mesh.vertices, edges=edges)
  wgs_graph = graph_to_latlon(graph, unit_sphere=unit_sphere)

  return wgs_graph


# TODO: add tests, in particular check that implementation works when computing graph stats (i.e. when considering
#  'coarse2fine` and `fine2fine` graphs, in case of the latter that vertices are counted twice)
def typed_to_latlon(graph: typed_graph.TypedGraph, edge_set_name: str) -> EquirectangularGraph:
  """Gets the graph (WGS coordinates of vertices and (undirected) edges)
  from a particular edge-set of a typed graph in 3D.

  Args:
      graph: TypedGraph representing a multi-mesh.
      edge_set_name: name of the edge set to be used.
  Returns:
      Tuple with vertices and undirected edges between them.
  """
  edge_set_key = graph.edge_key_by_name(edge_set_name)
  senders_nodes_name, receivers_nodes_name = edge_set_key.node_sets
  senders_nodes = graph.nodes[senders_nodes_name]
  receivers_nodes = graph.nodes[receivers_nodes_name]
  if senders_nodes_name != receivers_nodes_name:
    vertices = np.concatenate((senders_nodes.features, receivers_nodes.features))
    edge_set = graph.edges[edge_set_key]
    senders, receivers = edge_set.indices.senders, edge_set.indices.receivers
    receivers = len(senders_nodes.features) + receivers
    edges = (senders, receivers)
  else:
    vertices = senders_nodes.features
    indices = graph.edges[edge_set_key].indices
    edges = (indices.senders, indices.receivers)
  wgs_graph = graph_to_latlon(Graph(vertices=vertices, edges=edges))

  return wgs_graph


Point = tuple[float, float]
Points = Sequence[Point]
Line = Sequence[Point]
Lines = Sequence[Line]


def select(
  data: xarray.Dataset, variable: str, level: int | None = None, max_steps: int | None = None
) -> xarray.DataArray:
  field = data[variable]
  if "batch" in field.dims:
    field = field.isel(batch=0)
  if max_steps is not None and "time" in field.sizes and max_steps < field.sizes["time"]:
    field = field.isel(time=range(max_steps))
  if level is not None and "level" in field.coords:
    field = field.sel(level=level)
  return field


def scale(
  data: xarray.DataArray,
  center: float | None = None,
  robust: bool = False,
) -> tuple[xarray.DataArray, matplotlib.colors.Normalize, str]:
  vmin = float(np.nanpercentile(data.values, (2 if robust else 0)))
  vmax = float(np.nanpercentile(data.values, (98 if robust else 100)))
  if center is not None:
    diff = max(vmax - center, center - vmin)
    vmin = center - diff
    vmax = center + diff
  return (
    data,
    matplotlib.colors.Normalize(vmin, vmax),
    ("RdBu_r" if center is not None else "viridis"),
  )


def plot_data(
  data: dict[str, tuple[xarray.DataArray, matplotlib.colors.Normalize, str]],
  fig_title: str,
  plot_size: float = 5,
  robust: bool = False,
  cols: int = 4,
) -> tuple[Figure, Callable, int]:
  first_data = next(iter(data.values()))[0]
  max_steps = first_data.sizes.get("time", 1)
  assert all(max_steps == d.sizes.get("time", 1) for d, _, _ in data.values())

  cols = min(cols, len(data))
  rows = math.ceil(len(data) / cols)
  figure = plt.figure(figsize=(plot_size * 2 * cols, plot_size * rows))
  figure.suptitle(fig_title, fontsize=16)
  figure.subplots_adjust(wspace=0, hspace=0)
  figure.tight_layout()

  images = []
  for i, (title, (plot_data, norm, cmap)) in enumerate(data.items()):
    ax = figure.add_subplot(rows, cols, i + 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    im = ax.imshow(plot_data.isel(time=0, missing_dims="ignore"), norm=norm, origin="lower", cmap=cmap)
    plt.colorbar(
      mappable=im,
      ax=ax,
      orientation="vertical",
      pad=0.02,
      aspect=16,
      shrink=0.75,
      cmap=cmap,
      extend=("both" if robust else "neither"),
    )
    images.append(im)

  def update(frame):
    if "time" in first_data.dims:
      # Any resolution: xarray keeps non-nanosecond timedeltas.
      td = datetime.timedelta(seconds=float(first_data["time"].values[frame] / np.timedelta64(1, "s")))
      figure.suptitle(f"{fig_title}, {td}", fontsize=16)
    else:
      figure.suptitle(fig_title, fontsize=16)
    for im, (plot_data, _norm, _cmap) in zip(images, data.values(), strict=False):
      im.set_data(plot_data.isel(time=frame, missing_dims="ignore"))

  return figure, update, max_steps


def get_points_and_lines(wgs_graph: EquirectangularGraph) -> tuple[Points, Lines]:
  """Returns points and lines from a Graph.

  Args:
     wgs_graph: geospatially localized vertices and undirected edges between them.
  Returns:
     Tuple with points (pairs of longitude, latitude) and lines (sequences of points) representing graph.

  """
  latitudes, longitudes = wgs_graph.vertices
  # points use (longitude, latitude) ordering to comply with other plot utils and notebooks.
  points = [(lon, lat) for lon, lat in zip(longitudes, latitudes, strict=False)]
  lines = [[points[n1], points[n2]] for (n1, n2) in zip(wgs_graph.edges[0], wgs_graph.edges[1], strict=False)]

  return points, lines


def get_line_collection(wgs_graph: EquirectangularGraph, **kwargs) -> mc.LineCollection:
  """Gets a LineCollection for plotting the graph.

  Args:
     wgs_graph: geospatially localized vertices and undirected edges between them.
     **kwargs: additional arguments to pass to matplotlib.collections.LineCollection.
  Returns:
     LineCollection for plotting the graph.

  """
  _, line_segments = get_points_and_lines(wgs_graph)
  line_collection = mc.LineCollection(line_segments, **kwargs)
  return line_collection


def fix_longitude(plot_f):
  def new_plot_f(*args, **kwargs):
    args = (wrap_longitude(da) if isinstance(da, xarray.DataArray) else da for da in args)
    return plot_f(*args, **kwargs)

  return new_plot_f


@fix_longitude
def mesh_size_plot(alpha, q_low=0.2, q_high=0.8, normalize=False):
  min = np.nanquantile(alpha, q_low)
  max = np.nanquantile(alpha, q_high)
  alpha = np.clip(alpha, min, max)
  if normalize:
    alpha = (alpha - min) / (max - min)
  fig = plt.figure()
  ax = fig.add_subplot(111, projection=ccrs.Robinson())
  imshow = ax.imshow(alpha, origin="lower", transform=ccrs.PlateCarree())
  fig.colorbar(imshow, orientation="vertical")
  return fig
