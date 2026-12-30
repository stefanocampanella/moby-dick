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
"""Tests of the graph stores (`mobydick.graphs.graph_store`): the grid, the meshes and the graphs of a model in the groups of a Zarr store."""

import dataclasses

import numpy as np
import pytest
import xarray as xr
import zarr
from zarr.codecs import BloscCodec

from mobydick.geometry.gis import cartesian_to_lat_lon, cartesian_unit_sphere_crs
from mobydick.geometry.grid import Grid
from mobydick.graphs import graph_store, icosahedral, model_graphs
from mobydick.graphs.config import GraphConfig
from mobydick.graphs.mesh import MeshData, faces_to_edges
from mobydick.graphs.model_graphs import Bipartite, ModelGraphs


def _ocean_like(splits: int = 2) -> MeshData:
  """An icosahedral mesh with its northern cap removed: an open mesh, like an ocean mesh."""
  # Entries as TOML multi-line strings give them, with line breaks inside.
  mesh = icosahedral.get_multi_mesh_data(
    splits, description=["  A mesh\n  on two lines\n  ", "second"], license=["A license\n"]
  )
  graph = mesh.mesh_graph
  lat, _ = cartesian_to_lat_lon(graph.vertices)
  keep = (lat[graph.faces] < 60.0).all(axis=1)
  used = np.unique(graph.faces[keep])
  index = np.full(len(graph.vertices), -1)
  index[used] = np.arange(len(used))
  faces = index[graph.faces[keep]]
  graph = dataclasses.replace(graph, vertices=graph.vertices[used], faces=faces, edges=faces_to_edges(faces))
  assert mesh.mesh_size is not None
  return dataclasses.replace(mesh, mesh_graph=graph, mesh_size=mesh.mesh_size[used])


def _grid() -> Grid:
  lat, lon = np.arange(-85.0, 90.0, 10.0, dtype=np.float32), np.arange(0.0, 360.0, 10.0)
  mask = np.broadcast_to(lat[:, None] < 50.0, (lat.size, lon.size)).copy()
  mask[:, 10:14] = False  # A continent.
  return Grid(lat=lat, lon=lon, mask=mask)


@pytest.fixture(scope="module")
def hierarchy() -> ModelGraphs:
  return model_graphs.build([_ocean_like(2), _ocean_like(1)], _grid(), 0.6, 1.5)


def _assert_same_bipartite(got: Bipartite, want: Bipartite) -> None:
  np.testing.assert_array_equal(got.senders, want.senders)
  np.testing.assert_array_equal(got.receivers, want.receivers)
  if want.weights is None:
    assert got.weights is None
  else:
    assert got.weights is not None
    np.testing.assert_allclose(got.weights, want.weights, rtol=1e-6)


def test_the_graphs_read_back_as_written(hierarchy, tmp_path):
  """Every array comes back unchanged: the grid (coordinates and mask), each mesh (vertices bit for bit, faces,
  directed processor edges, mesh size, size fields, description and license as one text each, line breaks inside
  kept), the encoders and decoders of every level (decoder weights to float32 precision), and the encoder radius."""
  fields = [{"uniform": np.full(len(mesh.mesh_graph.vertices), 1e6)} for mesh in hierarchy.meshes]
  path = tmp_path / "graphs.zarr"
  graph_store.write_graph_store(path, hierarchy, fields)
  read = graph_store.read_graph_store(path)
  assert read.num_levels == 2 and read.radius_query_fraction_edge_length == 0.6
  assert read.decoder_circumradius_factor == 1.5
  for got, want in zip(read.grid, hierarchy.grid, strict=True):
    np.testing.assert_array_equal(got, want)
  assert read.grid.mask.dtype == bool and read.grid.lat.dtype == np.float32
  for level, (got, want) in enumerate(zip(read.meshes, hierarchy.meshes, strict=True)):
    np.testing.assert_array_equal(got.mesh_graph.vertices, want.mesh_graph.vertices)
    np.testing.assert_array_equal(got.mesh_graph.faces, want.mesh_graph.faces)
    for got_edges, want_edges in zip(got.mesh_graph.edges, want.mesh_graph.edges, strict=True):
      np.testing.assert_array_equal(got_edges, want_edges)
    assert got.mesh_size is not None and want.mesh_size is not None
    np.testing.assert_array_equal(got.mesh_size, want.mesh_size)
    assert got.description == ["\n".join(want.description)] and got.license == want.license
    np.testing.assert_array_equal(graph_store.read_size_fields(path, level)["uniform"], fields[level]["uniform"])
    _assert_same_bipartite(read.encoders[level], hierarchy.encoders[level])
    _assert_same_bipartite(read.decoders[level], hierarchy.decoders[level])


def test_one_group_per_node_set_and_graph(hierarchy, tmp_path):
  """The store has the grid, each mesh, and one encoder (finer to coarser) and one decoder (coarser to finer) per pair
  of consecutive levels, every array one chunk (graphs are read whole) compressed with Blosc."""
  path = tmp_path / "graphs.zarr"
  graph_store.write_graph_store(path, hierarchy)
  with xr.open_datatree(path, engine="zarr") as tree:
    assert set(tree.groups) == {
      "/",
      "/grid",
      "/mesh0",
      "/mesh1",
      "/grid_to_mesh0",
      "/mesh0_to_grid",
      "/mesh0_to_mesh1",
      "/mesh1_to_mesh0",
    }
    assert set(tree["mesh0_to_mesh1"].data_vars) == {"senders", "receivers"}
    assert set(tree["mesh1_to_mesh0"].data_vars) == {"senders", "receivers", "weights"}
  for name in ("grid/mask", "mesh0/vertices", "mesh1_to_mesh0/weights"):
    array = zarr.open_array(path / name, mode="r")
    assert array.chunks == array.shape
    assert [type(codec) for codec in array.compressors] == [BloscCodec]


def test_empty_graphs_are_written(tmp_path):
  """A graph without edges (e.g. an encoder whose mesh is far from every grid node) is written and read back."""
  mesh = icosahedral.get_multi_mesh_data(1)
  graphs = model_graphs.build([mesh], _grid(), 0.6, 1.5)
  empty = Bipartite(senders=np.zeros(0, np.int64), receivers=np.zeros(0, np.int64))
  graphs = dataclasses.replace(graphs, encoders=[empty])
  path = tmp_path / "graphs.zarr"
  graph_store.write_graph_store(path, graphs)
  assert len(graph_store.read_graph_store(path).encoders[0].senders) == 0


@pytest.mark.parametrize(
  ("change", "message"),
  [
    ("encoder_sender", "grid -> mesh0 graph has senders outside the 5 nodes of grid"),
    ("decoder_receiver", "mesh0 -> grid graph has receivers outside"),
    ("partial_receiver", "decoder must give each node 0 or 3 edges"),
    ("empty_decoder", "decoder must give each node 0 or 3 edges"),
    ("mask_shape", "grid mask has shape"),
  ],
)
def test_graphs_that_do_not_fit_their_nodes_are_refused(change, message):
  """Graphs whose indices leave their node sets (a stale or edited file, edges built for another mask) are refused
  when built or read, as the model would clamp or drop such indices without an error; so are a decoder node with
  other than 0 or 3 edges (not the vertices of a face), a decoder that reaches no node and a mask that is not
  (lat, lon)."""
  grid = Grid(lat=np.array([0.0, 10.0]), lon=np.array([0.0, 40.0, 80.0]), mask=np.array([[1, 1, 1], [1, 1, 0]], bool))
  graphs = model_graphs.build([icosahedral.get_multi_mesh_data(1)], grid, 0.6, 1.5)
  encoder, decoder = graphs.encoders[0], graphs.decoders[0]
  assert decoder.weights is not None
  changes = {
    "encoder_sender": {"encoders": [Bipartite(encoder.senders + 5, encoder.receivers)]},
    "decoder_receiver": {"decoders": [Bipartite(decoder.senders, decoder.receivers + 1, decoder.weights)]},
    "partial_receiver": {"decoders": [Bipartite(decoder.senders[1:], decoder.receivers[1:], decoder.weights[1:])]},
    "empty_decoder": {"decoders": [Bipartite(decoder.senders[:0], decoder.receivers[:0], decoder.weights[:0])]},
    "mask_shape": {"grid": Grid(lat=grid.lat, lon=grid.lon, mask=grid.mask.T)},
  }
  with pytest.raises(ValueError, match=message):
    dataclasses.replace(graphs, **changes[change])


def test_decoders_may_leave_nodes_out(tmp_path):
  """A decoder that gives some nodes no edges (too far from the mesh, `model_graphs.decoder`) is accepted and written
  as it is."""
  graphs = model_graphs.build([icosahedral.get_multi_mesh_data(1)], _grid(), 0.6, 1.5)
  decoder = graphs.decoders[0]
  assert decoder.weights is not None
  partial = Bipartite(decoder.senders[3:], decoder.receivers[3:], decoder.weights[3:])
  path = tmp_path / "graphs.zarr"
  graph_store.write_graph_store(path, dataclasses.replace(graphs, decoders=[partial]))
  np.testing.assert_array_equal(graph_store.read_graph_store(path).decoders[0].receivers, partial.receivers)


def test_only_earth_centred_metres_are_written(tmp_path):
  """Graph stores hold WGS84 Earth-centred coordinates in metres (the graphs are built in them): a mesh on the unit
  sphere is refused."""
  graph = icosahedral.get_multi_mesh_graph(1, crs=cartesian_unit_sphere_crs)
  # The grid (in metres) is far from every face: without a cutoff every point is still decoded.
  meshes = [MeshData(mesh_graph=graph, mesh_size=None, description=[], license=[])]
  graphs = model_graphs.build(meshes, _grid(), 0.6, np.inf)
  with pytest.raises(ValueError, match="Earth-centred WGS84"):
    graph_store.write_graph_store(tmp_path / "unit.zarr", graphs)


def test_a_link_to_a_graph_store_is_replaced_and_its_target_kept(hierarchy, tmp_path):
  """With overwrite, an output that is a link to a graph store becomes the new store, and the store it pointed to (e.g.
  a shared copy) is kept."""
  graph_store.write_graph_store(tmp_path / "shared.zarr", hierarchy)
  (tmp_path / "graphs.zarr").symlink_to(tmp_path / "shared.zarr")
  single = model_graphs.build([icosahedral.get_multi_mesh_data(1)], _grid(), 0.6, 1.5)
  graph_store.write_graph_store(tmp_path / "graphs.zarr", single, overwrite=True)
  assert not (tmp_path / "graphs.zarr").is_symlink()
  assert graph_store.read_graph_store(tmp_path / "graphs.zarr").num_levels == 1
  assert graph_store.read_graph_store(tmp_path / "shared.zarr").num_levels == hierarchy.num_levels


def test_the_digest_of_the_graphs_survives_the_store(tmp_path):
  """Graphs read from their store have the digest of those built, and graphs of another mesh or mask another one: a saved
  model is recognized by it as trained on the graphs at hand."""
  mask = np.ones((9, 18), bool)
  mask[:, :3] = False
  grid = Grid(lat=np.linspace(-80, 80, 9), lon=np.arange(0, 360, 20.0), mask=mask)
  built = model_graphs.build([icosahedral.get_multi_mesh_data(1)], grid, 0.6, 1.5)
  graph_store.write_graph_store(tmp_path / "graphs.zarr", built)
  assert graph_store.read_graph_store(tmp_path / "graphs.zarr").digest() == built.digest()
  finer = model_graphs.build([icosahedral.get_multi_mesh_data(2)], grid, 0.6, 1.5)
  smaller = model_graphs.build(
    [icosahedral.get_multi_mesh_data(1)], grid._replace(mask=np.roll(mask, 1, axis=1)), 0.6, 1.5
  )
  assert len({built.digest(), finer.digest(), smaller.digest()}) == 3


def test_the_nodes_are_renumbered_with_their_size_fields_and_graphs(tmp_path):
  """The mesh commands store each mesh with its nodes renumbered: the size fields follow their nodes, the graphs are
  those of the renumbered meshes, every encoder and processor sorted by receiver, and what is returned is what the
  store holds."""
  meshes = [_ocean_like(2), _ocean_like(1)]
  fields = [{"height": mesh.mesh_graph.vertices[:, 2]} for mesh in meshes]
  configs = GraphConfig(mask="mask", radius_query_fraction_edge_length=0.6, decoder_circumradius_factor=1.5)
  path = tmp_path / "graphs.zarr"
  written = graph_store.write_graphs(path, meshes, _grid(), configs, fields)
  read = graph_store.read_graph_store(path)
  assert read.digest() == written.digest()
  unordered = model_graphs.build(meshes, _grid(), 0.6, 1.5)
  for level, (mesh, original) in enumerate(zip(read.meshes, meshes, strict=True)):
    vertices = mesh.mesh_graph.vertices
    assert not np.array_equal(vertices, original.mesh_graph.vertices)
    np.testing.assert_array_equal(graph_store.read_size_fields(path, level)["height"], vertices[:, 2])
    for _, receivers in (mesh.mesh_graph.edges, (None, read.encoders[level].receivers)):
      assert (np.diff(receivers) >= 0).all()
    # The same edges between the same places.
    lower = model_graphs.grid_node_positions(_grid()) if level == 0 else read.meshes[level - 1].mesh_graph.vertices
    lower_original = lower if level == 0 else meshes[level - 1].mesh_graph.vertices
    got, want = (
      np.concatenate([below[graph.senders], above[graph.receivers]], axis=1)
      for graph, below, above in (
        (read.encoders[level], lower, vertices),
        (unordered.encoders[level], lower_original, original.mesh_graph.vertices),
      )
    )
    np.testing.assert_array_equal(np.unique(got, axis=0), np.unique(want, axis=0))
