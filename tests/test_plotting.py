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
"""Tests of the plotting helpers (plot_utils.py), with matplotlib's non-interactive Agg backend (see conftest.py)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from mobydick import plotting as plot_utils
from mobydick.geometry.gis import _cartesian_wkt
from mobydick.gnn import typed_graph
from mobydick.graphs.mesh import TriangleMesh


@pytest.fixture
def data() -> xr.Dataset:
  values = np.arange(2 * 3 * 2 * 4 * 5, dtype=float).reshape(2, 3, 2, 4, 5)
  return xr.Dataset(
    {"t": (("batch", "time", "level", "lat", "lon"), values)},
    coords={
      "time": np.arange(1, 4) * np.timedelta64(1, "D"),
      "level": [10, 20],
      "lat": np.linspace(-60, 60, 4),
      "lon": np.arange(0, 360, 72),
    },
  )


def test_select(data):
  """A variable of the first batch element, at a level, for at most max_steps steps."""
  selected = plot_utils.select(data, "t", level=20, max_steps=2)
  assert selected.dims == ("time", "lat", "lon")
  np.testing.assert_array_equal(selected.values, data["t"].isel(batch=0, time=[0, 1]).sel(level=20).values)


@pytest.mark.parametrize(
  ("center", "robust", "limits", "cmap"),
  [
    (None, False, (0.0, 100.0), "viridis"),
    (None, True, (2.0, 98.0), "viridis"),
    (30.0, False, (-40.0, 100.0), "RdBu_r"),
  ],
)
def test_scale(center, robust, limits, cmap):
  """Color limits from the data range (2-98 percentiles if robust), symmetric around the center if given."""
  values = xr.DataArray(np.linspace(0.0, 100.0, 101))
  _, norm, colormap = plot_utils.scale(values, center=center, robust=robust)
  np.testing.assert_allclose([norm.vmin, norm.vmax], limits)
  assert colormap == cmap


def test_plot_data_animates_the_time_steps(data):
  """One panel per field; the update function shows the frame's step and data."""
  fields = {name: plot_utils.scale(plot_utils.select(data, "t", level=level)) for name, level in (("a", 10), ("b", 20))}

  figure, update, num_frames = plot_utils.plot_data(fields, "title", plot_size=1)
  update(2)

  assert num_frames == 3
  panels = [axis for axis in figure.axes if axis.get_title() in fields]
  assert [axis.get_title() for axis in panels] == ["a", "b"]
  np.testing.assert_array_equal(panels[1].images[0].get_array(), fields["b"][0].isel(time=2).values)
  assert "3 days" in figure.get_suptitle()
  plt.close(figure)


def test_points_and_lines_of_a_graph():
  """Points are (longitude, latitude) pairs and lines join the ends of each edge."""
  graph = plot_utils.EquirectangularGraph(
    vertices=(np.array([0.0, 10.0, 20.0]), np.array([100.0, 110.0, 120.0])), edges=(np.array([0, 1]), np.array([1, 2]))
  )
  points, lines = plot_utils.get_points_and_lines(graph)
  assert points == [(100.0, 0.0), (110.0, 10.0), (120.0, 20.0)]
  assert lines == [[(100.0, 0.0), (110.0, 10.0)], [(110.0, 10.0), (120.0, 20.0)]]
  collection = plot_utils.get_line_collection(graph, linewidths=0.5)
  np.testing.assert_array_equal(collection.get_segments()[1], [[110.0, 10.0], [120.0, 20.0]])


def test_mesh_size_plot():
  """The mesh size map is drawn on a Robinson projection, clipped to the quantiles (and normalized to 0-1)."""
  lon = np.arange(0.0, 360.0, 30.0)
  size = xr.DataArray(
    np.random.default_rng(0).uniform(50.0, 150.0, (6, lon.size)),
    dims=("lat", "lon"),
    coords={"lat": np.linspace(-75, 75, 6), "lon": lon},
  )
  figure = plot_utils.mesh_size_plot(size, normalize=True)
  image = figure.axes[0].get_images()[0].get_array()
  assert np.nanmin(image) == 0.0 and np.nanmax(image) == 1.0
  plt.close(figure)


def _octahedron(radius: float = 1.0) -> TriangleMesh:
  """Vertices at the poles and on the equator at longitudes 0, 90, 180, 270."""
  vertices = radius * np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
  faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]])
  return TriangleMesh(vertices=vertices, faces=faces)


def test_graph_defaults_to_earth_centred_coordinates():
  """Like meshes, a graph's vertices default to WGS84 Earth-centred coordinates (the WKT, not a registry name)."""
  graph = plot_utils.Graph(vertices=np.zeros((2, 3)), edges=(np.array([0]), np.array([1])))
  assert graph.spatial_reference_system == _cartesian_wkt


EXPECTED_LATITUDES = [90.0, 0.0, 0.0, 0.0, 0.0, -90.0]


EXPECTED_LONGITUDES = [0.0, 0.0, 90.0, 180.0, 270.0]


def test_mesh_to_latlon():
  """Vertices on the unit sphere become (latitude, longitude) in degrees, longitudes in [0, 360); each edge of the
  faces appears once, undirected."""
  graph = plot_utils.mesh_to_latlon(_octahedron(), unit_sphere=True)

  latitudes, longitudes = graph.vertices
  np.testing.assert_allclose(latitudes, EXPECTED_LATITUDES, atol=1e-9)
  np.testing.assert_allclose(longitudes[1:5], EXPECTED_LONGITUDES[1:], atol=1e-9)
  edges = set(zip(*graph.edges, strict=True))
  assert len(edges) == 12
  assert all(s < r for s, r in edges)


def test_typed_to_latlon():
  """An edge set between two node sets is drawn on their concatenated vertices (receivers after senders); within one
  node set, on its vertices."""
  # On the WGS84 ellipsoid: the equator at the semi-major axis, the poles at the semi-minor one.
  semi_major = 6_378_137.0
  semi_minor = semi_major * (1 - 1 / 298.257223563)
  octahedron = _octahedron()
  poles, equator = octahedron.vertices[[0, 5]] * semi_minor, octahedron.vertices[1:5] * semi_major

  def nodes(features):
    return typed_graph.NodeSet(n_node=np.array([len(features)]), features=features)

  def edges(senders, receivers):
    indices = typed_graph.EdgesIndices(senders=np.array(senders), receivers=np.array(receivers))
    return typed_graph.EdgeSet(n_edge=np.array([len(senders)]), indices=indices, features=np.zeros((len(senders), 0)))

  between = typed_graph.EdgeSetKey("pole2equator", ("poles", "equator"))
  within = typed_graph.EdgeSetKey("ring", ("equator", "equator"))
  graph = typed_graph.TypedGraph(
    context=typed_graph.Context(n_graph=np.array([1]), features=()),
    nodes={"poles": nodes(poles), "equator": nodes(equator)},
    edges={between: edges([0, 1], [0, 2]), within: edges([0, 1, 2, 3], [1, 2, 3, 0])},
  )

  pole2equator = plot_utils.typed_to_latlon(graph, "pole2equator")
  latitudes, _ = pole2equator.vertices
  np.testing.assert_allclose(latitudes, [90.0, -90.0, 0.0, 0.0, 0.0, 0.0], atol=1e-9)
  np.testing.assert_array_equal(np.stack(pole2equator.edges), [[0, 1], [2, 4]])
  ring = plot_utils.typed_to_latlon(graph, "ring")
  np.testing.assert_allclose(ring.vertices[1], EXPECTED_LONGITUDES[1:], atol=1e-9)
  np.testing.assert_array_equal(np.stack(ring.edges), [[0, 1, 2, 3], [1, 2, 3, 0]])
