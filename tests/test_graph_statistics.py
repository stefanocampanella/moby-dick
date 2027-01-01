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
"""Tests of graph_statistics: the model's graphs (one mesh or a hierarchy), the statistics of each kind of graph,
coverage, edge lengths, triangle quality, the CLI and its output."""

import dataclasses
import io
import json
import os
import pathlib
import sys
from typing import Any

import click
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
import xarray as xr
from click.testing import CliRunner
from rich.console import Console

from mobydick.config import read_configs
from mobydick.geometry.gis import lat_lon_to_cartesian
from mobydick.geometry.grid import Grid, get_grid
from mobydick.graph_statistics import (
  commands,
  compute,
  config,
  geometry,
  graphs,
  quantities,
  regions,
  report,
  squashed,
  structure,
)
from mobydick.graphs import icosahedral, model_graphs
from mobydick.graphs.graph_store import write_graph_store
from mobydick.graphs.mesh import (
  MeshGraph,
  boundary_vertices,
  face_rows_from_boundary,
  faces_to_edges,
  format_position,
  longest_incident_edges,
  small_components,
)
from mobydick.leviathan.config import LeviathanConfig
from mobydick.leviathan.model import Leviathan
from mobydick.task import Task
from mobydick.training.config import TrainingConfig
from mobydick.xarray_utils import xarray_jax


def _grid(ocean_below: float = 70.0) -> Grid:
  lat, lon = np.arange(-75.0, 90.0, 30.0), np.arange(0.0, 360.0, 45.0)
  return Grid(lat=lat, lon=lon, mask=np.broadcast_to(lat[:, None] < ocean_below, (lat.size, lon.size)).copy())


def _graph(senders, receivers, num_senders, num_receivers, kind="encoder"):
  # Nodes 1° apart along a meridian: distinct positions, so the processors' distances are defined.
  senders_nodes = graphs.NodeSet("a", np.arange(num_senders, dtype=float), np.zeros(num_senders))
  receiver_nodes = senders_nodes if kind == "processor" else graphs.NodeSet("b", *np.zeros((2, num_receivers)))
  return graphs.Graph(
    "g", kind, np.array(senders, dtype=int), np.array(receivers, dtype=int), senders_nodes, receiver_nodes
  )


def _quantities(entry: dict, path: str = "") -> list[str]:
  """Paths of the quantities of a graph's or coverage entry's statistics that have no description."""
  missing = []
  for key, value in entry.items():
    if key in ("kind", "senders", "receivers", "lower", "upper", "basin", "ocean"):
      continue
    if key == "triangles":
      missing += _quantities(value, f"{path}{key}.")
    elif not isinstance(value, dict) or "description" not in value:
      missing.append(f"{path}{key}")
    elif key == "largest_component" and "value" not in value:
      missing += _quantities({k: v for k, v in value.items() if k != "description"}, f"{path}{key}.")
  return missing


def _reach_matrix(built: list[graphs.Graph], steps: list[int]) -> np.ndarray:
  """The squashed graph's dense boolean adjacency (receivers × senders) for one mesh or two, from the formula of the
  V-cycle written out by hand (numpy's product of boolean matrices is OR of ANDs):
  I + D0 (I + P0)^U0 [I + D1 (I + P1)^L1 E1] (I + P0)^L0 E0; without the second mesh's term if L1 = 0; and if L0 = U0 = 0 only
  the change of the second mesh passes: I + D0 D1 (I + P1)^L1 E1 E0."""
  dense = {g.name: squashed.adjacency(g).toarray() for g in built}

  def steps_on(name, count):
    identity = np.eye(dense[name].shape[0], dtype=bool)
    power = identity
    for _ in range(count):
      power = power @ (identity | dense[name])
    return power

  e0, d0 = dense["grid_to_mesh_0"], dense["mesh_0_to_grid"]
  inner = steps_on("mesh_0", steps[0])
  if "mesh_1" in dense:
    e1, d1 = dense["mesh_0_to_mesh_1"], dense["mesh_1_to_mesh_0"]
    correction = d1 @ steps_on("mesh_1", steps[1]) @ e1 @ inner if steps[1] else np.zeros_like(inner)
    inner = steps_on("mesh_0", steps[2]) @ (inner | correction) if steps[0] or steps[2] else correction
  return np.eye(e0.shape[1], dtype=bool) | d0 @ inner @ e0


def _config(steps: list[int], **settings) -> config.GraphStatisticsConfig:
  """Settings for `commands.compute` on graphs already built (the graph store is not opened)."""
  return config.GraphStatisticsConfig.model_validate(
    {"graph": "/graph.zarr", "message_passing_steps": steps, **settings}
  )


def _built(meshes, grid: Grid, radius_query_fraction: float = 0.6) -> list[graphs.Graph]:
  """The graphs of a model on `grid` and `meshes`, as graph-statistics reads them from a graph store."""
  return graphs.graph_list(model_graphs.build(meshes, grid, radius_query_fraction, 1.5))


@pytest.mark.parametrize("offset", [0.0, 1.0 / 12.0], ids=["dyadic", "twelfth"])
def test_graphs_equal_the_models(tiny_model, offset):
  """The statistics describe the graphs the model trains on: from the same graphs (of a graph store), the encoder,
  processor and decoder of the statistics are the edge sets of Leviathan's typed graphs, with the unmasked points as
  grid nodes; also on a grid shifted by 1/12°, whose coordinates are not exact in float32."""
  grid = _grid()
  grid = Grid(lat=grid.lat + offset, lon=grid.lon + offset, mask=grid.mask)
  model_graph_set = model_graphs.build([tiny_model.mesh_data], grid, 0.6, 1.5)
  settings = tiny_model.settings.model_copy(update={"decoder": "gnn"})  # The one with a graph.
  captured = {}

  def build():
    model = Leviathan(_settings=settings, _task=tiny_model.task, _graphs=model_graph_set)
    structures = {
      "grid_to_mesh_0": model._grid2mesh_graph_structure,
      "mesh_0": model._mesh_graph_structures[0],
      "mesh_0_to_grid": model._mesh2grid_graph_structure,
    }
    for name, typed in structures.items():
      (edges,) = typed.edges.values()
      captured[name] = (edges.indices.senders, edges.indices.receivers)

  hk.transform(build).init(None)
  built = graphs.graph_list(model_graph_set)
  assert [(g.name, g.kind) for g in built] == [
    ("grid_to_mesh_0", "encoder"),
    ("mesh_0", "processor"),
    ("mesh_0_to_grid", "decoder"),
  ]
  assert built[0].sender_nodes.size == grid.mask.sum()
  for graph in built:
    senders, receivers = captured[graph.name]
    np.testing.assert_array_equal(graph.senders, senders, err_msg=graph.name)
    np.testing.assert_array_equal(graph.receivers, receivers, err_msg=graph.name)


def test_hierarchy_has_mesh_to_mesh_encoders_and_decoders():
  """With N meshes there are N encoders, N processors and N decoders, in the order of the data flow; the mesh-to-mesh
  encoder connects the finer vertices within the radius of each coarser vertex (0.6 × its longest triangle edge, brute
  force) and the decoder sends 3 edges to every finer vertex."""
  meshes = [icosahedral.get_multi_mesh_data(splits) for splits in (2, 1)]
  built = _built(meshes, _grid(), 0.6)
  assert [g.name for g in built] == [
    "grid_to_mesh_0",
    "mesh_0_to_mesh_1",
    "mesh_0",
    "mesh_1",
    "mesh_1_to_mesh_0",
    "mesh_0_to_grid",
  ]
  encoder, decoder = built[1], built[4]
  fine, coarse = (m.mesh_graph.vertices for m in meshes)
  coarse_mesh = meshes[1].mesh_graph
  radius = 0.6 * longest_incident_edges(coarse_mesh.vertices, coarse_mesh.faces)
  within = np.linalg.norm(fine[:, None] - coarse[None], axis=-1) <= radius[None]
  assert set(zip(encoder.senders.tolist(), encoder.receivers.tolist(), strict=True)) == set(zip(*np.nonzero(within)))
  assert decoder.sender_nodes.name == "mesh_1" and decoder.receiver_nodes.size == len(fine)
  np.testing.assert_array_equal(np.bincount(decoder.receivers), 3)
  results = compute.compute(
    model_graphs.build(meshes, _grid(), 0.6, 1.5), _config([2, 1, 1], num_sources=4, squashed={"num_sources": 8})
  )
  assert [(c["lower"], c["upper"]) for c in results["coverage"]] == [("grid", "mesh_0"), ("mesh_0", "mesh_1")]
  assert results["coverage"][1]["lower_in_both"]["percent"] == 100.0


def test_summarize_gives_mean_std_and_quartiles():
  """Summaries have the mean, standard deviation, minimum, quartiles and maximum; no values give NaN."""
  summary = quantities.summarize(np.arange(9.0))
  assert list(summary) == ["mean", "std", "min", "p25", "p50", "p75", "max"]
  assert [summary[k] for k in ("min", "p25", "p50", "p75", "max")] == [0, 2, 4, 6, 8]
  assert summary["std"] == pytest.approx(np.sqrt(60 / 9))
  assert np.isnan(quantities.summarize(np.array([]))["mean"])


def _chain(edges: list[tuple[int, int]], num_nodes: int) -> scipy.sparse.csr_array:
  """The adjacency matrix of undirected `edges` given in one direction only: the path metrics read it as undirected."""
  senders, receivers = zip(*edges, strict=True)
  return scipy.sparse.csr_array((np.ones(len(edges), bool), (receivers, senders)), shape=(num_nodes, num_nodes))


@pytest.mark.parametrize(
  ("edges", "num_nodes", "diameter", "mean"),
  [
    ([(i, (i + 1) % 6) for i in range(6)], 6, 3, 1.8),  # Cycle: 2 × (1 + 2) + 3 over 5 other nodes.
    ([(i, i + 1) for i in range(4)], 5, 4, 2.0),  # Path: 2 × (4·1 + 3·2 + 2·3 + 1·4) / 20 ordered pairs.
  ],
  ids=["cycle", "path"],
)
def test_exact_path_statistics_are_the_known_values(edges, num_nodes, diameter, mean):
  """With every node as a source the values are exact: the diameter and mean shortest path length of a cycle of 6
  nodes (3, 1.8) and of a path of 5 nodes (4, 2.0), with edges given in one direction (read as undirected) and sources
  searched in chunks smaller than their number."""
  nodes = np.arange(num_nodes)
  sources = structure.sample_sources(nodes, 0, np.random.default_rng(0))
  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(structure, "SOURCES_PER_SEARCH", 2)
    stats = structure.path_statistics(_chain(edges, num_nodes), nodes, sources)
  assert stats["diameter"]["value"] == diameter and stats["diameter_exact"]["value"]
  assert stats["sources"]["value"] == num_nodes
  path = stats["shortest_path_length"]
  assert path["mean"] == pytest.approx(mean) and path["min"] == 1 and path["max"] == diameter


def test_sampled_diameter_is_a_two_sweep_lower_bound():
  """From one source at the end of a path graph's middle, the farthest node is an end, whose eccentricity is the
  diameter: the 2-sweep finds it although the source's own eccentricity is smaller."""
  stats = structure.path_statistics(_chain([(i, i + 1) for i in range(10)], 11), np.arange(11), np.array([5]))
  assert stats["diameter"]["value"] == 10 and not stats["diameter_exact"]["value"]
  assert stats["shortest_path_length"]["max"] == 5


def test_processor_statistics_measure_the_largest_component():
  """Components count every node, and nodes without edges count as isolated; the path metrics are those of the
  largest component only (the path, not the triangle); one-way edges (the boundary of an open mesh) are counted."""
  # A triangle (0-1-2) and a path (3-4-5-6), edges in both directions, and an isolated node 7.
  undirected = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6)]
  senders, receivers = zip(*(undirected + [(b, a) for a, b in undirected]), strict=True)
  graph = _graph(senders, receivers, 8, 8, kind="processor")
  stats = structure.processor_statistics(graph, 0, np.random.default_rng(0))
  assert stats["connected_components"]["value"] == 3 and stats["isolated_nodes"]["value"] == 1
  assert stats["edges_without_reverse"]["value"] == 0 and stats["density"]["value"] == pytest.approx(12 / 56)
  largest = stats["largest_component"]
  assert largest["nodes"]["value"] == 4 and largest["diameter"]["value"] == 3
  # Degree 0: node 7; 1: the path's ends; 2: the triangle and the path's middle.
  assert stats["out_degree"]["mean"] == pytest.approx(12 / 8) and stats["out_degree"]["min"] == 0
  one_way = _graph(senders[:-1], receivers[:-1], 8, 8, kind="processor")
  assert structure.processor_statistics(one_way, 0, np.random.default_rng(0))["edges_without_reverse"]["value"] == 1


def test_summary_tables_handle_graphs_without_paths_or_receivers():
  """A processor whose nodes are all isolated (no component to measure paths on) and an encoder with no receiver
  nodes print "-" instead of failing after the statistics were computed."""
  processor = _graph([], [], 3, 3, kind="processor")
  encoder = _graph([], [], 4, 0)
  processor_stats = structure.processor_statistics(processor, 0, np.random.default_rng(0))
  assert processor_stats["largest_component"]["value"] is None
  stats: dict[str, Any] = {
    "g": {"kind": "processor", **processor_stats},
    "e": {"kind": "encoder", **structure.encoder_statistics(encoder)},
  }
  buffer = io.StringIO()
  console = Console(file=buffer, width=200)
  console.print(report.graphs_table(stats))
  console.print(report.processors_table(stats))
  assert "-" in buffer.getvalue()


def test_json_output_has_no_nan_or_infinity():
  """JSON has no NaN or Infinity: they are written as null (e.g. the summary of no values, the edge ratio of a
  degenerate triangle), so strict parsers read the output."""
  value = {"a": float("nan"), "b": [1.0, float("inf"), {"c": -float("inf")}], "d": 2}
  assert report.finite_or_null(value) == {"a": None, "b": [1.0, None, {"c": None}], "d": 2}


def test_inverted_faces_are_counted():
  """Faces whose vertex order makes their normal point to the Earth's centre are counted as inverted, and only
  they."""
  mesh = icosahedral.get_multi_mesh_data(1).mesh_graph
  faces = np.asarray(mesh.faces).copy()
  faces[:3] = faces[:3, ::-1]  # Three inverted faces.
  flipped = dataclasses.replace(mesh, faces=faces)
  assert geometry.triangle_statistics(flipped)["inverted"]["value"] == 3
  assert geometry.triangle_statistics(mesh)["inverted"]["value"] == 0


def test_encoder_degrees_count_nodes_without_edges():
  """Degrees include nodes without edges (zeros), so the mean is edges / nodes."""
  stats = structure.encoder_statistics(_graph([0, 0, 1], [2, 2, 2], 4, 3))
  out_degree, in_degree = stats["sender_out_degree"], stats["receiver_in_degree"]
  assert out_degree["mean"] == pytest.approx(3 / 4) and out_degree["min"] == 0 and out_degree["max"] == 2
  assert in_degree["max"] == 3 and in_degree["p50"] == 0


def test_decoder_statistics_count_nodes_and_edges():
  """A decoder reports its node sets and edges, from which the graphs table gives the edges per receiver."""
  stats = structure.decoder_statistics(_graph([0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1], 4, 2, kind="decoder"))
  assert [stats[key]["value"] for key in ("sender_nodes", "receiver_nodes", "edges")] == [4, 2, 6]


def test_coverage_counts_nodes_of_both_levels():
  """A coarser node counts as covered when it receives an encoder edge or sends a decoder edge; a finer node by encoder
  and decoder separately, and in both."""
  encoder = _graph([0, 1], [0, 0], 3, 4)  # lower (3 nodes) -> upper (4 nodes)
  decoder = graphs.Graph(
    "d", "decoder", np.array([1, 1, 1]), np.array([0, 1, 2]), encoder.receiver_nodes, encoder.sender_nodes
  )
  result = structure.coverage(encoder, decoder)
  assert result["upper_in_encoder"]["count"] == 1 and result["upper_in_encoder"]["percent"] == 25.0
  assert result["upper_in_decoder"]["count"] == 1 and result["upper_in_either"]["count"] == 2
  assert result["lower_in_encoder"]["count"] == 2 and result["lower_in_decoder"]["percent"] == 100.0
  assert result["lower_in_both"]["count"] == 2


def test_geodesic_lengths_on_the_ellipsoid():
  """One degree of longitude on the equator is 111.32 km on WGS84, one degree of latitude there 110.57 km."""
  lengths = geometry.geodesic_lengths(
    np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])
  )
  np.testing.assert_allclose(lengths, [111_319.5, 110_574.4], rtol=1e-5)


def test_triangle_quality_of_equilateral_and_degenerate_triangles():
  """An equilateral triangle scores 1 in gamma and edge ratio and has 60° angles; a sliver has gamma close to 0;
  reversing the orientation (normal towards the Earth's centre) inverts a face without changing its metrics. `angle`
  has the three angles of every face."""
  r = 6.4e6
  vertices = np.array([[r, 0, 0], [r, 1e3, 0], [r, 5e2, 5e2 * np.sqrt(3)], [r, 5e2, 1.0]])
  faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 1]])
  quality = geometry.triangle_quality(vertices, faces)
  assert set(quality) == {*geometry.TRIANGLE_QUALITY, "inverted"}
  for name in ("gamma", "edge_ratio"):
    assert quality[name][0] == pytest.approx(1.0), name
  assert quality["min_angle"][0] == pytest.approx(60.0) and quality["max_angle"][0] == pytest.approx(60.0)
  assert quality["angle"].shape == (9,)
  np.testing.assert_allclose(quality["angle"].reshape(3, 3).sum(1), 180.0)
  assert quality["area_km2"][0] == pytest.approx(np.sqrt(3) / 4)
  assert quality["gamma"][1] < 0.01 and quality["edge_ratio"][1] > 1.9
  assert quality["inverted"].tolist() == [False, False, True] and quality["gamma"][2] == pytest.approx(1.0)


def test_icosahedral_triangles_are_nearly_equilateral():
  """The finest faces of the refined icosahedron on the ellipsoid are close to equilateral and none is inverted (all
  faces of a closed mesh are oriented outwards)."""
  mesh = icosahedral.get_multi_mesh_data(3).mesh_graph
  quality = geometry.triangle_quality(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces))
  assert not quality["inverted"].any()
  assert quality["gamma"].min() > 0.9
  assert quality["min_angle"].min() > 45


def _strip(columns: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
  """A flat patch of (columns + 1) × (rows + 1) vertices 100 km apart near the equator, two triangles per cell: vertex
  (i, j) is i + j (columns + 1)."""
  i, j = np.meshgrid(np.arange(columns + 1), np.arange(rows + 1))
  lat, lon = (0.9 * j).reshape(-1), (0.9 * i).reshape(-1)
  vertices = lat_lon_to_cartesian(lat, lon)
  faces = []
  for row in range(rows):
    for column in range(columns):
      v = column + row * (columns + 1)
      faces += [[v, v + 1, v + columns + 2], [v, v + columns + 2, v + columns + 1]]
  return vertices, np.array(faces)


def _mesh(vertices: np.ndarray, faces: np.ndarray) -> MeshGraph:
  return MeshGraph(vertices=vertices, faces=faces, edges=faces_to_edges(faces))


def test_boundary_vertices_and_rows_of_faces_from_the_boundary():
  """On an open patch the boundary vertices are those of its outline (edges of one face only), the faces touching
  them are row 0, those sharing a vertex with row 0 are row 1, and the inner ones deeper (2); a closed mesh has no
  boundary, so all its faces are deeper."""
  vertices, faces = _strip(6, 6)
  boundary = boundary_vertices(faces, len(vertices))
  i, j = np.arange(49) % 7, np.arange(49) // 7
  np.testing.assert_array_equal(boundary, (i == 0) | (i == 6) | (j == 0) | (j == 6))
  rows = face_rows_from_boundary(faces, len(vertices))
  # Cells by their distance from the outline: 20 outer cells, 12 in the next ring, 4 inner ones.
  assert np.bincount(rows).tolist() == [2 * 20, 2 * 12, 2 * 4]
  closed = icosahedral.get_multi_mesh_data(1).mesh_graph
  assert not boundary_vertices(closed.faces, len(closed.vertices)).any()
  assert (face_rows_from_boundary(closed.faces, len(closed.vertices)) == 2).all()


def test_threshold_shares_poor_locations_and_targets():
  """A patch of right triangles (45° angles, gamma 0.83) passes the targets. Moving an inner vertex almost onto a
  neighbour flattens its faces: the worst-gamma and smallest-angle targets fail, the faces count below the thresholds
  they cross, and each poor face is located once, none of them at the boundary. Targets come from the settings."""
  vertices, faces = _strip(6, 6)
  stats = geometry.triangle_statistics(_mesh(vertices, faces))
  assert stats["targets"]["passed"]["value"]
  assert stats["thresholds"]["gamma_below_0.8"]["count"] == 0
  assert stats["thresholds"]["min_angle_below_30"]["count"] == 0
  # Move vertex (2, 2), two rows from the outline, almost onto its diagonal neighbour (3, 3).
  squeezed = vertices.copy()
  v = 2 + 2 * 7
  squeezed[v] = 0.98 * vertices[v + 8] + 0.02 * vertices[v]
  stats = geometry.triangle_statistics(_mesh(squeezed, faces))
  targets = stats["targets"]
  assert not targets["passed"]["value"]
  assert not targets["min_gamma"]["passed"] and not targets["min_angle"]["passed"]
  assert targets["min_gamma"]["value"] < 0.4 and targets["min_gamma"]["target"] == 0.4
  poor = stats["thresholds"]["gamma_below_0.8"]["count"]
  assert poor > 0 and stats["thresholds"]["gamma_below_0.5"]["count"] <= poor
  located = stats["poor_faces"]
  assert sum(located[name]["count"] for name in geometry.POOR_LOCATIONS.values()) == poor
  assert located["touching_boundary"]["count"] == 0 and located["one_row_in"]["count"] > 0
  lenient = config.QualityTargetsConfig(min_gamma=0.0, max_percent_poor=100.0, min_angle=0.0)
  graph = _mesh(squeezed, faces)
  assert geometry.triangle_statistics(graph, lenient)["targets"]["passed"]["value"]


def test_degenerate_and_inverted_faces_fail_the_targets():
  """A face with two coincident vertices (NaN gamma and angles) counts as poor and below every threshold, and fails the
  worst-gamma and smallest-angle targets, whose values are those of the other faces; an inverted face fails the
  target of its own. A share limit of 100 % accepts a mesh whose faces are all poor."""
  vertices, faces = _strip(3, 3)
  degenerate = np.concatenate([faces, [[0, 0, 1]]])
  stats = geometry.triangle_statistics(_mesh(vertices, degenerate))
  targets = stats["targets"]
  assert not targets["min_gamma"]["passed"] and not targets["min_angle"]["passed"]
  assert np.isfinite(targets["min_gamma"]["value"]) and targets["min_gamma"]["value"] > 0.8
  for name in geometry.QUALITY_THRESHOLDS:
    if name != "max_angle_above_90":
      assert stats["thresholds"][name]["count"] == 1, name
  assert stats["poor_faces"]["touching_boundary"]["count"] == 1
  inverted = faces.copy()
  inverted[4] = inverted[4, ::-1]
  targets = geometry.triangle_statistics(_mesh(vertices, inverted))["targets"]
  assert targets["no_inverted"]["value"] == 1 and not targets["no_inverted"]["passed"]
  assert not targets["passed"]["value"] and targets["min_gamma"]["passed"]
  # Flatten every cell: all faces poor, accepted only by a 100 % limit.
  flat = vertices * np.array([1.0, 1.0, 0.0]) + np.array([0.0, 0.0, 1.0]) * vertices[:, 2:] * 0.2
  lenient = config.QualityTargetsConfig(min_gamma=0.0, max_percent_poor=100.0, min_angle=0.0)
  share = geometry.triangle_statistics(_mesh(flat, faces), lenient)["targets"]["max_percent_poor"]
  assert share["value"] == 100.0 and share["passed"]


def test_small_components_are_listed_and_logged(caplog):
  """A lone triangle far from the main patch (an enclosed sea meshed as one element) is a component of one face: it is
  logged as a warning with its position; the patch itself is not."""
  vertices, faces = _strip(4, 4)
  lone = lat_lon_to_cartesian(np.array([43.0, 43.0, 43.9]), np.array([34.0, 35.0, 34.5]))
  vertices = np.concatenate([vertices, lone])
  faces = np.concatenate([faces, [[25, 26, 27]]])
  with caplog.at_level("WARNING"):
    geometry.triangle_statistics(_mesh(vertices, faces), name="mesh_1")
  assert caplog.text.count("connected component") == 1
  assert "mesh_1: a connected component of 1 face(s) and 3 vertices at 43.30° N, 34.50° E" in caplog.text
  assert len(small_components(vertices, faces, 1000)) == 2
  # 0 turns the check off.
  caplog.clear()
  with caplog.at_level("WARNING"):
    geometry.triangle_statistics(_mesh(vertices, faces), small_component_max_faces=0)
  assert "connected component" not in caplog.text


def test_positions_name_their_hemispheres():
  """Positions in messages are absolute degrees with N/S and E/W, not signed degrees with fixed hemispheres."""
  assert format_position(-20.0, -30.0) == "20.00° S, 30.00° W"
  assert format_position(43.3, 34.5) == "43.30° N, 34.50° E"


def test_cli_prints_tables_and_writes_described_statistics(mask_path, tmp_path, write_config):
  """moby-dick graph-statistics reads a graph store, prints the summary tables to stdout and, with --json, writes every
  quantity with a description; the icosahedral mesh covers every unmasked point of the synthetic grid in the encoder and
  the decoder. Without --json no file is written; an existing JSON file is kept, and settings with steps for another
  number of meshes are refused."""
  graph_path = tmp_path / "graphs.zarr"
  grid = get_grid(mask_path)
  write_graph_store(graph_path, model_graphs.build([icosahedral.get_multi_mesh_data(2)], grid, 0.6, 1.5))
  config_path = write_config(
    {
      "graph": str(graph_path),
      "message_passing_steps": [1],
      "num_sources": 8,
      "squashed": {"num_sources": 16, "max_steps_to_connect": 8},
      "basin_connections": [{"basin": "west", "ocean": "east"}],
    }
  )
  regions_path = write_config(
    {
      "regions": [
        {"name": "west", "polygons": [[[-180.0, -90.0], [0.0, -90.0], [0.0, 90.0], [-180.0, 90.0]]]},
        {"name": "east", "polygons": [[[0.0, -90.0], [180.0, -90.0], [180.0, 90.0], [0.0, 90.0]]]},
      ]
    },
    name="regions.toml",
  )
  output = tmp_path / "stats.json"
  arguments = [str(config_path), str(regions_path), "--json", str(output), "--log-level", "warning"]
  result = CliRunner().invoke(commands.graph_statistics_command, arguments)
  assert result.exit_code == 0, result.output
  titles = [
    "Graphs",
    "Edge lengths",
    "Degrees",
    "Processors",
    "Coverage",
    "Squashed",
    "Basin connectivity",
  ]
  for title in [
    *titles,
    "Triangle quality of mesh_0",
    "Poor triangles of mesh_0",
    "Where the poor triangles of mesh_0 are",
    "Quality targets",
  ]:
    assert title in result.output

  def reject(constant):
    raise ValueError(f"{constant} is not JSON")

  stats = json.loads(output.read_text(), parse_constant=reject)
  assert list(stats["graphs"]) == ["grid_to_mesh_0", "mesh_0", "mesh_0_to_grid"]
  entries = [*stats["graphs"].items(), *(("coverage", c) for c in stats["coverage"])]
  basins = [("basin_connections", b) for b in stats["basin_connections"]]
  for name, entry in [*entries, ("squashed", stats["squashed"]), *basins]:
    assert _quantities(entry) == [], name
  processor = stats["graphs"]["mesh_0"]
  assert processor["nodes"]["value"] == 162 and processor["connected_components"]["value"] == 1
  assert (
    processor["largest_component"]["nodes"]["value"] == 162 and processor["largest_component"]["sources"]["value"] == 8
  )
  assert stats["coverage"][0]["lower_in_encoder"]["percent"] == 100.0
  assert stats["coverage"][0]["lower_in_decoder"]["percent"] == 100.0
  assert 0 < processor["edge_length_km"]["min"] <= processor["edge_length_km"]["max"]
  assert processor["triangles"]["inverted"]["value"] == 0
  assert processor["triangles"]["targets"]["passed"]["value"]
  assert stats["squashed"]["message_passing_steps"]["value"] == [1] and stats["squashed"]["out_degree"]["max"] > 0
  assert stats["settings"]["graph"] == str(graph_path) and stats["radius_query_fraction_edge_length"] == 0.6
  (halves,) = stats["basin_connections"]
  assert halves["basin"] == "west" and halves["basin_nodes"]["value"] > 0 and halves["ocean_nodes"]["value"] > 0
  result = CliRunner().invoke(commands.graph_statistics_command, arguments)
  assert result.exit_code != 0 and "exists" in result.output
  files = sorted(tmp_path.iterdir())
  result = CliRunner().invoke(commands.graph_statistics_command, [*arguments[:2], "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  assert "Quality targets" in result.output and sorted(tmp_path.iterdir()) == files
  two_meshes = config_path.read_text().replace("message_passing_steps = [1]", "message_passing_steps = [1, 1, 1]")
  config_path.write_text(two_meshes)
  result = CliRunner().invoke(
    commands.graph_statistics_command, [*arguments[:2], "--json", str(tmp_path / "other.json")]
  )
  assert result.exit_code != 0 and "3 numbers, not the 1 of a V-cycle over 1 meshes" in str(result.exception)


@pytest.mark.parametrize(
  ("splits", "steps"),
  [
    ((1,), [0]),
    ((1,), [1]),
    ((1,), [2]),
    ((2, 1), [1, 2, 1]),
    ((2, 1), [2, 0, 1]),
    ((2, 1), [0, 0, 0]),
    ((2, 1), [0, 1, 0]),
  ],
)
def test_squashed_reach_equals_the_matrix_product(splits, steps):
  """Propagating boolean indicator vectors through the operations gives the columns (forward) and rows (backward) of
  the squashed graph's adjacency, computed independently as a product of dense matrices, for one mesh and a V-cycle
  on two meshes with different steps: every grid node reaches itself, and the backward pass is the transpose of the
  forward one."""
  built = _built([icosahedral.get_multi_mesh_data(s) for s in splits], _grid(), 0.6)
  expected = _reach_matrix(built, steps)
  operations, sizes = squashed.schedule(built, steps), squashed.node_sizes(built)
  nodes = np.arange(expected.shape[0])
  np.testing.assert_array_equal(squashed.reach(operations, sizes, "grid", nodes), expected.T)
  np.testing.assert_array_equal(squashed.reach(operations, sizes, "grid", nodes, backward=True), expected)


def test_squashed_statistics_are_exact_with_every_node_sampled():
  """With every grid node sampled and every edge measured, the degrees are the squashed adjacency's row and column
  sums without the self-loops, the edge estimate is exact, and the horizon is the mean geodesic distance over the
  pairs it links; batches of any size give the same values."""
  grid = _grid()
  built = _built([icosahedral.get_multi_mesh_data(1)], grid, 0.6)
  adjacency = _reach_matrix(built, [1]) & ~np.eye(built[0].sender_nodes.size, dtype=bool)
  nodes = np.arange(adjacency.shape[0])
  stats = squashed.squashed_statistics(built, [1], nodes, 10_000, 5, np.random.default_rng(0))
  assert stats["edges"]["value"] == pytest.approx(adjacency.sum())
  assert stats["out_degree"]["mean"] == pytest.approx(adjacency.sum(axis=0).mean())
  assert stats["in_degree"]["max"] == adjacency.sum(axis=1).max()
  receivers, senders = np.nonzero(adjacency)
  lat, lon = built[0].sender_nodes.lat, built[0].sender_nodes.lon
  lengths = geometry.geodesic_lengths(lat[senders], lon[senders], lat[receivers], lon[receivers]) / 1000
  assert stats["horizon_km"]["mean"] == pytest.approx(lengths.mean())
  assert stats["horizon_km"]["max"] == pytest.approx(lengths.max())
  other_batch = squashed.squashed_statistics(built, [1], nodes, 10_000, 64, np.random.default_rng(0))
  assert other_batch["horizon_km"] == stats["horizon_km"]
  # Per receiver: the mean distance to its senders (a column of the adjacency).
  receiver_means = [
    geometry.geodesic_lengths(np.full(len(s), lat[r]), np.full(len(s), lon[r]), lat[s], lon[s]).mean() / 1000
    for r, s in ((r, np.flatnonzero(adjacency[r])) for r in nodes)
    if len(s)
  ]
  assert stats["receiver_mean_distance_km"]["mean"] == pytest.approx(np.mean(receiver_means))


def test_message_passing_steps_reach_every_node_within_that_many_hops():
  """L steps reach the nodes within at most L hops, not only those exactly L hops away: each step ORs the
  neighbours into the state, so (I + P)^L = I + P + ... + P^L. On a path graph 0-1-2-3-4, two steps from node 0 reach
  nodes 0, 1 and 2, and backward from node 4 nodes 2, 3 and 4."""
  undirected = [(0, 1), (1, 2), (2, 3), (3, 4)]
  senders, receivers = zip(*(undirected + [(b, a) for a, b in undirected]), strict=True)
  path = _graph(senders, receivers, 5, 5, kind="processor")
  operations = [squashed._operation(path)] * 2
  reached = squashed.reach(operations, {"a": 5}, "a", np.array([0, 4]))
  np.testing.assert_array_equal(reached, [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]])
  np.testing.assert_array_equal(
    squashed.reach(operations, {"a": 5}, "a", np.array([4]), backward=True), [[0, 0, 1, 1, 1]]
  )


@pytest.mark.parametrize("steps", [1, 2, (1, 1, 1), (1, 0, 1), (0, 1, 0), (0, 1, 1)])
def test_reach_matches_the_models_dependencies(steps):
  """`reach` describes the dependencies of a Leviathan model built with moby-dick's code (random weights, 5° grid
  with land, icosahedral mesh with 3 refinements, so that a grid point reaches about 2–30 % of the others; also with a
  coarser mesh, as a V-cycle, where a mesh without steps hands on only what it gets):
  - perturbing the input at a grid point changes the output only inside its domain of influence (forward reach);
  - the forward-mode derivative of the outputs with respect to that input is nonzero exactly on that domain (a finite
    perturbation leaves some points of the domain unchanged: their derivative, below 1e-6, is lost in float32
    rounding of outputs of order 1);
  - the gradient of the output at a grid point with respect to the inputs is nonzero exactly on its receptive field
    (backward reach).
  Both directions are thus exact: `reach` misses no dependency and adds none."""
  # Longitudes off the meridians of the mesh's edges, where a point would have an interpolation weight of 0.
  lat, lon = np.arange(-87.5, 90.0, 5.0), np.arange(0.0, 360.0, 5.0) + 0.7
  mask = np.broadcast_to(lat[:, None] < 70.0, (lat.size, lon.size)).copy()
  mask[10:14, 20:30] = False  # A continent: grid points without nodes, and coasts.
  meshes = [icosahedral.get_multi_mesh_data(3)]
  decoder = "gnn"
  if isinstance(steps, tuple):
    # Two meshes with the edges of their own triangles only, so that no edge spans the domain. The coarser one covers the
    # south only: finer nodes in the north get nothing from it, and those on its edges have interpolation weights of 0.
    meshes, decoder = [icosahedral.get_multi_mesh_data(splits) for splits in (3, 2)], "interpolation"
    for i, mesh in enumerate(meshes):
      vertices, faces = mesh.mesh_graph.vertices, mesh.mesh_graph.faces
      if i:
        used, faces = np.unique(faces[vertices[faces][:, :, 2].max(axis=1) < 2e6], return_inverse=True)
        vertices, faces = vertices[used], faces.reshape(-1, 3)
      own_edges = dataclasses.replace(mesh.mesh_graph, vertices=vertices, faces=faces, edges=faces_to_edges(faces))
      meshes[i] = dataclasses.replace(mesh, mesh_graph=own_edges, mesh_size=None)
  settings = LeviathanConfig(latent_size=4, edge_latent_size=4, gnn_msg_steps=steps, hidden_layers=1, decoder=decoder)
  model_graph_set = model_graphs.build(meshes, Grid(lat=lat, lon=lon, mask=mask), 0.6, 1.5)
  task = Task(
    input_variables=("zos",), target_variables=("zos",), forcing_variables=("2t",), levels=(0,), input_duration="1D"
  )
  rng = np.random.default_rng(0)

  def field(day: int) -> xr.DataArray:
    return xr.DataArray(
      rng.normal(size=(1, 1, lat.size, lon.size)).astype(np.float32),
      dims=("batch", "time", "lat", "lon"),
      coords={"time": np.array([day], dtype="timedelta64[D]"), "lat": lat, "lon": lon},
    )

  inputs, targets, forcings = xr.Dataset({"zos": field(0)}), xr.Dataset({"zos": field(1)}), xr.Dataset({"2t": field(1)})

  def model(i, t, f):
    return Leviathan(_settings=settings, _task=task, _graphs=model_graph_set)(i, t, f)

  transformed = hk.transform(model)
  params = transformed.init(jax.random.key(0), inputs, targets, forcings)

  @jax.jit
  def predict(zos: jax.Array) -> jax.Array:
    """The predicted (lat, lon) field from the input field (batch and time of size 1)."""
    data = xarray_jax.Dataset({"zos": xarray_jax.DataArray(zos, dims=inputs.zos.dims, coords=inputs.zos.coords)})
    return xarray_jax.unwrap_data(transformed.apply(params, None, data, targets, forcings)["zos"])[0, 0]

  def point_output(zos: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(predict(zos) * weights)

  gradient = jax.jit(jax.grad(point_output))
  zos = jnp.asarray(inputs.zos.values)
  unperturbed = np.asarray(predict(zos))

  built = graphs.graph_list(model_graph_set)
  operations, sizes = squashed.schedule(built, settings.cycle_steps), squashed.node_sizes(built)
  points = np.flatnonzero(mask.reshape(-1))  # Grid node -> flattened grid point.
  nodes = np.array([0, len(points) // 3, len(points) // 2, len(points) - 1])
  domains = squashed.reach(operations, sizes, "grid", nodes)
  receptive_fields = squashed.reach(operations, sizes, "grid", nodes, backward=True)

  def on_grid(reached: np.ndarray) -> np.ndarray:
    grid = np.zeros(mask.shape, dtype=bool)
    grid.reshape(-1)[points[reached]] = True
    return grid

  for node, domain, receptive_field in zip(nodes, map(on_grid, domains), map(on_grid, receptive_fields), strict=True):
    i, j = np.unravel_index(points[node], mask.shape)
    # Non-trivial sets: far from the whole ocean, and more than the point itself, except in the north when only the coarser
    # mesh, which does not cover it, has steps.
    alone = steps == (0, 1, 0) and lat[i] > 20
    assert (domain.sum() == 1) == (receptive_field.sum() == 1) == alone
    assert domain.sum() < mask.sum() // 2 and receptive_field.sum() < mask.sum() // 2
    changed = np.asarray(predict(zos.at[0, 0, i, j].add(1.0))) != unperturbed
    assert changed[i, j] and not np.any(changed & ~domain), node
    _, derivative = jax.jvp(predict, (zos,), (jnp.zeros_like(zos).at[0, 0, i, j].set(1.0),))
    np.testing.assert_array_equal(np.asarray(derivative) != 0, domain, err_msg=f"node {node}")
    weights = jnp.zeros(mask.shape, jnp.float32).at[i, j].set(1.0)
    dependencies = np.asarray(gradient(zos, weights))[0, 0] != 0
    np.testing.assert_array_equal(dependencies, receptive_field, err_msg=f"node {node}")


def test_the_steps_must_be_those_of_a_v_cycle():
  """One number per mesh, as before the V-cycle, is an error for a hierarchy: the steps on the way up are missing."""
  built = _built([icosahedral.get_multi_mesh_data(s) for s in (2, 1)], _grid(), 0.6)
  with pytest.raises(ValueError, match="2 meshes need 3 numbers of steps"):
    squashed.schedule(built, [1, 1])


def test_hierarchy_keeps_the_paths_of_the_finer_mesh():
  """On the way up the V-cycle each decoder ORs the coarser mesh's result into the finer mesh's state (skip
  connections, as in a U-Net), so the squashed graph of a hierarchy contains that of its finest mesh alone with the
  same steps: the paths that never leave mesh 0 still count."""
  grid = _grid()
  meshes = [icosahedral.get_multi_mesh_data(s) for s in (2, 1)]
  hierarchy = _built(meshes, grid, 0.6)
  single = _built(meshes[:1], grid, 0.6)
  nodes = np.arange(hierarchy[0].sender_nodes.size)
  with_coarse = squashed.reach(squashed.schedule(hierarchy, [1, 1, 0]), squashed.node_sizes(hierarchy), "grid", nodes)
  alone = squashed.reach(squashed.schedule(single, [1]), squashed.node_sizes(single), "grid", nodes)
  assert np.all(with_coarse | ~alone) and with_coarse.sum() > alone.sum()


def test_sampled_horizon_weights_senders_by_their_out_degree():
  """When only a few edges per sender are measured, each counts for out-degree / measured edges, so the horizon stays
  an estimate of the mean over all edges (not over senders): close to the exact value on a fine icosahedral mesh."""
  built = _built([icosahedral.get_multi_mesh_data(2)], _grid(), 0.6)
  nodes = np.arange(built[0].sender_nodes.size)
  exact = squashed.squashed_statistics(built, [2], nodes, 10_000, 64, np.random.default_rng(0))
  sampled = squashed.squashed_statistics(built, [2], nodes, 8, 64, np.random.default_rng(0))
  assert exact["out_degree"]["max"] > 8  # Some senders have more edges than the 8 measured.
  assert sampled["horizon_km"]["mean"] == pytest.approx(exact["horizon_km"]["mean"], rel=0.05)


def test_weighted_summary_counts_each_value_by_its_weight():
  """A value of weight 3 counts as three copies: the weighted summary equals the summary of the repeated values."""
  weighted = quantities.weighted_summarize(np.array([1.0, 2.0, 5.0]), np.array([1.0, 3.0, 1.0]))
  repeated = quantities.summarize(np.array([1.0, 2.0, 2.0, 2.0, 5.0]))
  for key in ("mean", "std", "min", "p50", "max"):
    assert weighted[key] == pytest.approx(repeated[key])
  assert np.isnan(quantities.weighted_summarize(np.array([]), np.array([]))["mean"])


def test_regions_are_the_nodes_inside_their_polygons():
  """A node is in a region when its (longitude, latitude) is inside any of the region's polygons, with longitudes 0–360
  of the grid brought to -180–180 as the polygons' (350° is -10°)."""
  nodes = graphs.NodeSet("grid", np.array([35.0, 35.0, 35.0, 50.0, 35.0]), np.array([350.0, -10.0, 10.0, 350.0, 5.0]))
  square = [(-15.0, 30.0), (-5.0, 30.0), (-5.0, 40.0), (-15.0, 40.0)]
  triangle = [(0.0, 30.0), (20.0, 30.0), (0.0, 50.0)]
  np.testing.assert_array_equal(regions.in_region(nodes, [square]), [True, True, False, False, False])
  np.testing.assert_array_equal(regions.in_region(nodes, [triangle]), [False, False, True, False, True])
  np.testing.assert_array_equal(regions.in_region(nodes, [square, triangle]), [True, True, True, False, True])


@pytest.mark.parametrize(("splits", "steps"), [((2,), [1]), ((2, 1), [1, 1, 1])])
def test_basin_connectivity_matches_the_matrix_product(splits, steps):
  """The shares of each region's nodes whose input reaches the other equal those of the squashed adjacency (dense
  matrix product), and the fewest steps that connect the regions are the smallest n whose adjacency with n steps on every
  mesh links them, in each direction; regions too far apart for the largest number of steps tried give None."""
  grid = _grid()
  built = _built([icosahedral.get_multi_mesh_data(s) for s in splits], grid, 0.6)
  nodes = built[0].sender_nodes
  basin = (nodes.lat < -50) & (nodes.lon < 100)  # Far south.
  ocean = (nodes.lat > 40) & (nodes.lon > 200)  # Far north, on the other side.
  stats = squashed.basin_connectivity(built, steps, "south", basin, "north", ocean, max_steps=8)
  adjacency = _reach_matrix(built, steps)  # Receivers × senders.
  assert stats["basin_nodes_reaching_ocean"]["count"] == adjacency[np.ix_(ocean, basin)].any(axis=0).sum()
  assert stats["ocean_nodes_reaching_basin"]["count"] == adjacency[np.ix_(basin, ocean)].any(axis=0).sum()

  def fewest(sources, targets):
    for n in range(9):
      if _reach_matrix(built, [n] * len(steps))[np.ix_(targets, sources)].any():
        return n
    return None

  expected = fewest(basin, ocean)
  assert expected is not None and expected >= 1  # Not connected without message passing.
  assert stats["steps_basin_to_ocean"]["value"] == expected
  assert stats["steps_ocean_to_basin"]["value"] == fewest(ocean, basin)
  too_few = squashed.basin_connectivity(built, steps, "south", basin, "north", ocean, max_steps=expected - 1)
  assert too_few["steps_basin_to_ocean"]["value"] is None


def test_nodes_in_both_regions_count_for_the_basin():
  """Regions that overlap (polygons meeting at a strait) would be linked with no step: the shared nodes count for the
  basin only, so the ocean is the rest of its region."""
  built = _built([icosahedral.get_multi_mesh_data(2)], _grid(), 0.6)
  nodes = built[0].sender_nodes
  basin = nodes.lat < -50
  ocean = (nodes.lat < -50) & (nodes.lon < 100) | (nodes.lat > 40)
  overlapping = squashed.basin_connectivity(built, [1], "south", basin, "ocean", ocean, max_steps=8)
  separate = squashed.basin_connectivity(built, [1], "south", basin, "ocean", ocean & ~basin, max_steps=8)
  assert (basin & ocean).any()
  assert overlapping["ocean_nodes"]["value"] == (ocean & ~basin).sum()
  for key in ("steps_basin_to_ocean", "steps_ocean_to_basin", "basin_nodes_reaching_ocean"):
    assert overlapping[key] == separate[key]


def test_regions_file_is_validated(tmp_path, write_config):
  """The regions file holds only [[regions]], with unique names and vertices within the longitude and latitude
  ranges, and every basin connection of the settings names regions of it: otherwise reading fails before any
  computation."""
  square = [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]
  settings = write_config(
    {"graph": "/g.zarr", "message_passing_steps": [1], "basin_connections": [{"basin": "a", "ocean": "b"}]}
  )
  both = write_config({"regions": [{"name": "a", "polygons": square}, {"name": "b", "polygons": square}]}, "r.toml")
  config_read, regions_read = commands.read_settings(settings, both)
  assert [region.name for region in regions_read.regions] == ["a", "b"] and len(config_read.basin_connections) == 1
  only_a = write_config({"regions": [{"name": "a", "polygons": square}]}, "a.toml")
  with pytest.raises(click.ClickException, match=r"not in .*a.toml: \['b'\]"):
    commands.read_settings(settings, only_a)
  twice = write_config({"regions": [{"name": "a", "polygons": square}] * 2}, "twice.toml")
  with pytest.raises(click.ClickException, match="unique"):
    commands.read_settings(settings, twice)
  outside = write_config({"regions": [{"name": "a", "polygons": [[[400.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]}]}, "o.toml")
  with pytest.raises(click.ClickException, match="longitude"):
    commands.read_settings(settings, outside)
  extra = write_config({"regions": [{"name": "a", "polygons": square}], "seed": 1}, "extra.toml")
  with pytest.raises(click.ClickException, match="seed"):
    commands.read_settings(settings, extra)


def test_compute_rejects_connections_without_regions():
  """`compute` called without the regions that the basin connections name fails at once, before any statistics."""
  meshes = [icosahedral.get_multi_mesh_data(1)]
  settings = _config([1], basin_connections=[{"basin": "a", "ocean": "b"}])
  with pytest.raises(ValueError, match="undefined regions"):
    compute.compute(model_graphs.build(meshes, _grid(), 0.6, 1.5), settings)


def test_regions_across_the_antimeridian():
  """A polygon drawn with longitudes beyond 180 covers the nodes on both sides of the antimeridian, given as 0–360 or
  as -180–180, including a node at exactly 180° (which is -180° in the other convention)."""
  nodes = graphs.NodeSet("grid", np.zeros(5), np.array([180.0, 190.0, -170.0, 170.0, -150.0]))
  bering = [(175.0, -5.0), (195.0, -5.0), (195.0, 5.0), (175.0, 5.0)]
  np.testing.assert_array_equal(regions.in_region(nodes, [bering]), [True, True, True, False, False])
  config.RegionConfig.model_validate({"name": "Bering", "polygons": [bering]})
  with pytest.raises(ValueError, match="longitude"):
    config.RegionConfig.model_validate({"name": "a", "polygons": [[(350.0, 0.0), (361.0, 0.0), (355.0, 5.0)]]})


def test_shipped_settings_describe_the_production_model(data_dir):
  """configs/analysis/graph_statistics.toml describes the model of configs/training/production_run.toml: same graph
  file and message passing steps, so its statistics are those of the graphs that model trains on (the values are
  repeated in the two files, and this test keeps them equal)."""
  configs = pathlib.Path(__file__).parents[1] / "configs"
  settings, _ = commands.read_settings(
    configs / "analysis" / "graph_statistics.toml", configs / "analysis" / "ocean_regions.toml"
  )
  training = read_configs(configs / "training" / "production_run.toml", schema=TrainingConfig)
  assert settings.graph == training.graph.path
  assert settings.message_passing_steps == list(training.model.cycle_steps)


def test_graph_statistics_is_imported_only_when_it_runs():
  """Importing the command line loads the graph statistics package only when its command runs or --help lists it, so
  other commands (training on every rank) do not import it; the command is still listed and runs through the group."""
  import subprocess

  probe = "import sys, mobydick.cli; print('mobydick.graph_statistics.commands' in sys.modules)"
  result = subprocess.run(
    [sys.executable, "-c", probe],
    capture_output=True,
    text=True,
    check=True,
    env={**os.environ, "MOBYDICK_NO_BANNER": "1", "PYTHONPATH": os.pathsep.join(sys.path)},
  )
  assert result.stdout.strip().splitlines()[-1] == "False"
  from mobydick.cli import cli

  assert "graph-statistics" in CliRunner().invoke(cli, ["--help"]).output
  result = CliRunner().invoke(cli, ["graph-statistics", "--help"])
  assert result.exit_code == 0 and "REGIONS_PATH" in result.output


def test_unknown_settings_are_rejected():
  """A misspelt setting fails instead of being ignored."""
  with pytest.raises(ValueError, match="num_source"):
    _config([1], num_source=3)


def test_shipped_settings_are_valid(data_dir):
  """configs/analysis/graph_statistics.toml and ocean_regions.toml validate together: the settings' top-level keys come
  before the tables (keys after a table header belong to the table), and every connection's regions exist. The graph
  file is in the data directory."""
  directory = pathlib.Path(__file__).parents[1] / "configs" / "analysis"
  settings, regions_read = commands.read_settings(directory / "graph_statistics.toml", directory / "ocean_regions.toml")
  assert settings.message_passing_steps == [8, 8, 8]
  assert settings.graph == str(data_dir / "geometry/hierarchy_20km_80km_coast_20km.zarr")
  assert len(settings.basin_connections) == 11 and len(regions_read.regions) == 18
