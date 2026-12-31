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
"""Tests of `moby-dick make-icosahedral-mesh`: the multi-mesh written to a graph store and read back."""

import pathlib

import numpy as np
import pyproj
import pytest
import xarray as xr
import zarr
from click.testing import CliRunner

from mobydick.cli import cli
from mobydick.geometry.grid import get_grid
from mobydick.graphs import icosahedral
from mobydick.graphs.commands import make_icosahedral_mesh
from mobydick.graphs.graph_store import read_graph_store

SPLITS = 2


def _same_crs(wkt_a: str, wkt_b: str) -> bool:
  return pyproj.CRS(wkt_a) == pyproj.CRS(wkt_b)


def _write_config(tmp_path: pathlib.Path, mask_path: str, extra: str = "") -> pathlib.Path:
  path = tmp_path / "icosahedral.toml"
  path.write_text(
    f'description = "A test mesh"\nlicense = "A test license"\nsplits = {SPLITS}\n'
    + extra
    + f'[graph]\nmask = "{mask_path}"\nradius_query_fraction_edge_length = 0.6\ndecoder_circumradius_factor = 1.5\n'
  )
  return path


def test_make_icosahedral_mesh(tmp_path, mask_path):
  """The CLI writes the multi-mesh of the config so that reading it gives it back, with its nodes renumbered: vertices,
  finest faces, the edges of all levels (also those that are not edges of the finest faces), GraphCast's mesh size, the spatial
  reference system, description and license; with the grid of the mask and the graphs between them."""
  output = tmp_path / "out" / "icosahedral.zarr"
  result = CliRunner().invoke(
    make_icosahedral_mesh, [str(_write_config(tmp_path, mask_path)), str(output), "--log-level", "warning"]
  )
  assert result.exit_code == 0, result.output

  graphs = read_graph_store(output)
  mesh_data = graphs.meshes[0]

  expected = icosahedral.get_multi_mesh_data(SPLITS)
  graph, expected_graph = mesh_data.mesh_graph, expected.mesh_graph
  # The index in the multi-mesh of each node of the store.
  order = np.linalg.norm(graph.vertices[:, None] - expected_graph.vertices[None], axis=-1).argmin(axis=1)
  np.testing.assert_array_equal(np.sort(order), np.arange(len(expected_graph.vertices)))
  np.testing.assert_array_equal(graph.vertices, expected_graph.vertices[order])
  np.testing.assert_array_equal(order[graph.faces], expected_graph.faces)
  edges, expected_edges = (
    np.stack(ends, axis=1) for ends in ([order[ends] for ends in graph.edges], expected_graph.edges)
  )
  np.testing.assert_array_equal(np.unique(edges, axis=0), np.unique(expected_edges, axis=0))
  assert len(edges) == len(expected_edges)
  # The coarser levels add edges that the finest faces do not have.
  assert len(graph.edges[0]) > 3 * len(graph.faces)
  assert _same_crs(graph.spatial_reference_system, expected_graph.spatial_reference_system)
  assert mesh_data.mesh_size is not None and expected.mesh_size is not None
  np.testing.assert_allclose(mesh_data.mesh_size, expected.mesh_size)
  assert mesh_data.description == ["A test mesh"] and mesh_data.license == ["A test license"]
  np.testing.assert_array_equal(graphs.grid.mask, get_grid(mask_path).mask)
  assert graphs.num_levels == 1 and len(graphs.encoders[0].senders) > 0


def test_the_store_says_which_dataset_its_mask_comes_from(tmp_path, mask_path):
  """The graph store records the dataset and snapshot written in the mask's attributes, so that a published store can be
  traced to the version of the data its grid was made from; the other attributes of the mask are not copied."""
  mask = xr.open_dataarray(mask_path, engine="zarr").load()
  source = {"input_dataset": "s3://bucket/dataset", "input_dataset_snapshot": "ABC"}
  mask.assign_attrs(**source, history="made").to_zarr(tmp_path / "mask", zarr_format=3)
  output = tmp_path / "icosahedral.zarr"
  config = str(_write_config(tmp_path, str(tmp_path / "mask")))
  result = CliRunner().invoke(make_icosahedral_mesh, [config, str(output)])
  assert result.exit_code == 0, result.output
  attributes = zarr.open_group(output, mode="r").attrs
  assert {name: attributes.get(name) for name in source} == source and "history" not in attributes


def test_settings_paths_are_relative_to_the_data_directory(tmp_path, mask_path, monkeypatch):
  """Through the moby-dick group, the mask of the settings is found in --data-dir, which wins over MOBYDICK_DATA_DIR:
  settings name their inputs relative to one data directory, wherever the data are."""
  mask = pathlib.Path(mask_path)
  monkeypatch.setenv("MOBYDICK_DATA_DIR", str(tmp_path / "elsewhere"))
  output = tmp_path / "icosahedral.zarr"
  arguments = ["--data-dir", str(mask.parent), "make-icosahedral-mesh", str(_write_config(tmp_path, mask.name))]
  result = CliRunner(env={"MOBYDICK_NO_BANNER": "1"}).invoke(cli, [*arguments, str(output), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  np.testing.assert_array_equal(read_graph_store(output).grid.mask, get_grid(mask_path).mask)


def test_make_icosahedral_mesh_replaces_only_a_graph_store(tmp_path, mask_path):
  """An existing graph store is replaced only with --overwrite, and any other existing directory not even then:
  writing deletes the output directory, so a mistyped OUTPUT_PATH (e.g. the geometry directory) must not lose it."""
  output = tmp_path / "icosahedral.zarr"
  config = str(_write_config(tmp_path, mask_path))
  assert CliRunner().invoke(make_icosahedral_mesh, [config, str(output)]).exit_code == 0
  result = CliRunner().invoke(make_icosahedral_mesh, [config, str(output)])
  assert result.exit_code != 0 and "--overwrite" in result.output
  assert CliRunner().invoke(make_icosahedral_mesh, [config, str(output), "--overwrite"]).exit_code == 0
  assert read_graph_store(output).num_levels == 1
  other = tmp_path / "geometry"
  (other / "uniform_50km.zarr").mkdir(parents=True)
  result = CliRunner().invoke(make_icosahedral_mesh, [config, str(other), "--overwrite"])
  assert result.exit_code != 0 and "not a graph store" in result.output
  assert (other / "uniform_50km.zarr").is_dir()


@pytest.mark.parametrize(
  "settings", ["splits = 2\nunknown = 1\n", "splits = -1\n"], ids=["unknown_key", "negative_splits"]
)
def test_invalid_icosahedral_config_is_a_click_error(tmp_path, settings):
  """Unknown keys and a negative number of refinements are reported as a CLI error before anything is written."""
  config = tmp_path / "icosahedral.toml"
  config.write_text(settings)
  output = tmp_path / "icosahedral.zarr"
  result = CliRunner().invoke(make_icosahedral_mesh, [str(config), str(output)])
  assert result.exit_code != 0 and "Invalid configuration" in result.output
  assert not output.exists()
