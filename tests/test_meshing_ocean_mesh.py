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
"""Tests of moby-dick make-ocean-mesh (mobydick.meshing, the `mesh` extra) on synthetic coastlines: a ring at 70°S,
meshed with a coarse uniform field, and a continent with an inland sea behind a narrow channel. Skipped without the
extra."""

import itertools
import pathlib
import shutil

import numpy as np
import pytest
import scipy.sparse
from click.testing import CliRunner
from osgeo import ogr, osr
from scipy.sparse import csgraph

pytest.importorskip("seamsh", reason="mesh generation needs the mesh extra")
pytest.importorskip("gmsh", reason="mesh generation needs the mesh extra")

from mobydick.geometry.gis import (
  cartesian_crs,
  cartesian_to_lat_lon,
  get_transform,
  lat_lon_to_cartesian,
  stereographic_crs,
)
from mobydick.geometry.grid import get_grid
from mobydick.graphs.graph_store import read_graph_store, read_size_fields
from mobydick.graphs.mesh import MeshData, boundary_vertices, face_components, faces_to_edges
from mobydick.meshing.commands import make_ocean_mesh
from mobydick.meshing.config import LevelConfig
from mobydick.meshing.ocean_mesh import msh_paths
from mobydick.meshing.size_fields import PointRefinementField

COAST_LATITUDE = -70.0


def _graph_table(directory: pathlib.Path) -> str:
  """The [graph] settings of the test configs: the mask the coastline fixtures copy into their directory."""
  return f'[graph]\nmask = "{directory / "mask"}"\nradius_query_fraction_edge_length = 0.6\ndecoder_circumradius_factor = 1.5\n'


def read_mesh(path: pathlib.Path, level: int = 0) -> MeshData:
  return read_graph_store(path).meshes[level]


@pytest.fixture
def coastline(tmp_path, mask_path) -> pathlib.Path:
  """A shapefile with one closed coastline, a ring at 70°S: the ocean is north of it, including the North Pole (the
  origin of the stereographic plane, where boundary coarsening starts); and a copy of the synthetic mask."""
  shutil.copytree(mask_path, tmp_path / "mask")
  srs = osr.SpatialReference()
  srs.ImportFromEPSG(4326)
  srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
  source = ogr.GetDriverByName("ESRI Shapefile").CreateDataSource(str(tmp_path / "coast.shp"))
  layer = source.CreateLayer("coast", srs, ogr.wkbLineString)
  layer.CreateField(ogr.FieldDefn("featurecla", ogr.OFTString))
  line = ogr.Geometry(ogr.wkbLineString)
  for lon in np.append(np.arange(-180.0, 180.0, 5.0), -180.0):
    line.AddPoint_2D(float(lon), COAST_LATITUDE)
  feature = ogr.Feature(layer.GetLayerDefn())
  feature.SetField("featurecla", "Coastline")
  feature.SetGeometry(line)
  layer.CreateFeature(feature)
  source = None  # Closes and writes the shapefile.
  return tmp_path


def _write_config(path: pathlib.Path, extra: str = "") -> pathlib.Path:
  path.write_text(
    'description = "A test mesh"\nlicense = "A test license"\n'
    "[gmsh]\nverbosity = 0\n"
    f'[domain]\nfilepath = "{path.parent / "coast.shp"}"\ncurve_type = "polyline"\n'
    '[[coarsen_boundaries.fields]]\nname = "uniform"\nvalue = 200_000.0\n'
    '[[fields]]\nname = "uniform"\nvalue = 1_000_000.0\n' + _graph_table(path.parent) + extra
  )
  return path


def test_make_ocean_mesh(coastline):
  """The CLI meshes the ocean north of the coastline and stores the description and the mesh size at every node, with
  the grid of the mask and the graphs between them."""
  config = _write_config(coastline / "mesh.toml")
  output = coastline / "out" / "mesh.zarr"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  graphs = read_graph_store(output)
  mesh_data = graphs.meshes[0]
  vertices = mesh_data.mesh_graph.vertices
  latitudes = np.degrees(np.arcsin(vertices[:, 2] / np.linalg.norm(vertices, axis=1)))
  assert len(vertices) > 100
  # Boundary nodes lie on the (piecewise linear) coastline, a little north of 70°S between its points.
  assert latitudes.min() > COAST_LATITUDE - 0.5
  assert latitudes.max() > 80.0
  assert mesh_data.mesh_size is not None
  np.testing.assert_allclose(mesh_data.mesh_size, 1_000_000.0)
  assert " ".join(mesh_data.description) == "A test mesh" and " ".join(mesh_data.license) == "A test license"
  # The boundary is the coastline, every node is in a triangle, and the edges are those of the triangles.
  graph = mesh_data.mesh_graph
  boundary = boundary_vertices(graph.faces, len(vertices))
  assert boundary.any() and not boundary.all()
  assert latitudes[boundary].max() < COAST_LATITUDE + 0.5
  assert np.isin(np.arange(len(vertices)), graph.faces).all()
  senders, receivers = faces_to_edges(graph.faces)
  by_receiver = np.lexsort((senders, receivers))
  np.testing.assert_array_equal(graph.edges[0], senders[by_receiver])
  np.testing.assert_array_equal(graph.edges[1], receivers[by_receiver])
  # The grid is the mask's, with an encoder to the mesh and a decoder from it to every grid node.
  grid = get_grid(coastline / "mask")
  for got, want in zip(graphs.grid, grid, strict=True):
    np.testing.assert_array_equal(got, want)
  assert graphs.radius_query_fraction_edge_length == 0.6 and len(graphs.encoders[0].senders) > 0
  np.testing.assert_array_equal(graphs.decoders[0].receivers, np.repeat(np.arange(grid.mask.sum()), 3))


def test_point_refinement_field():
  """The size is `size` at a point and grows by `growth` per metre of distance from the nearest point, whether the
  points are given in Earth-centred or stereographic coordinates (seamsh uses the latter, moby-dick the former)."""
  field = PointRefinementField(points=[(0.0, 0.0), (0.0, 90.0)], size=250.0, growth=0.02)
  # At the first point, 0.9° east of it, and 0.9° west of the second point (the nearest one).
  at = lat_lon_to_cartesian(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.9, 89.1]))
  sizes = field.mesh_size_3d(at, cartesian_crs)
  chord = np.linalg.norm(at[1] - at[0])  # ~100 km
  np.testing.assert_allclose(sizes, [250.0, 250.0 + 0.02 * chord, 250.0 + 0.02 * chord], rtol=1e-6)
  stereographic = get_transform(cartesian_crs, stereographic_crs)(at)
  np.testing.assert_allclose(field.mesh_size_3d(stereographic, stereographic_crs), sizes, rtol=1e-6)


@pytest.fixture
def channel_coastline(tmp_path, mask_path) -> pathlib.Path:
  """The 70°S ring (the ocean's outer boundary in the North Pole stereographic plane) and a continent at the equator
  (lon 0-40, lat ±20) holding an inland sea (lon 15-25, lat ±5) joined to the ocean by a channel 0.2° (22 km) wide
  along the equator from lon 25 to 40, all as Natural Earth-like coastline lines; and a copy of the synthetic mask."""
  shutil.copytree(mask_path, tmp_path / "mask")
  srs = osr.SpatialReference()
  srs.ImportFromEPSG(4326)
  srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
  source = ogr.GetDriverByName("ESRI Shapefile").CreateDataSource(str(tmp_path / "coast.shp"))
  layer = source.CreateLayer("coast", srs, ogr.wkbLineString)
  layer.CreateField(ogr.FieldDefn("featurecla", ogr.OFTString))
  ring = [(float(lon), COAST_LATITUDE) for lon in np.append(np.arange(-180.0, 180.0, 5.0), -180.0)]
  continent = [(40, 0.1), (40, 20), (0, 20), (0, -20), (40, -20), (40, -0.1), (25, -0.1), (25, -5), (15, -5), (15, 5)]
  continent += [(25, 5), (25, 0.1), (40, 0.1)]

  def densified(points, step=0.5):
    # Points every `step` degrees at most, as a real coastline has.
    out = []
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
      n = max(1, int(np.ceil(max(abs(x1 - x0), abs(y1 - y0)) / step)))
      out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    return out + [points[-1]]

  for points in (ring, densified(continent)):
    line = ogr.Geometry(ogr.wkbLineString)
    for lon, lat in points:
      line.AddPoint_2D(float(lon), float(lat))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField("featurecla", "Coastline")
    feature.SetGeometry(line)
    layer.CreateFeature(feature)
  source = None  # Closes and writes the shapefile.
  return tmp_path


@pytest.mark.parametrize("refined", [False, True], ids=["channel_closed", "channel_refined"])
def test_a_narrow_channel_needs_refinement_to_keep_the_sea_behind_it(channel_coastline, refined):
  """A coarsening size larger than a channel's width closes it, and the sea behind it is not meshed; refining the
  coarsening size and the mesh size at the channel (point_refinement, as for the Bosporus) keeps the sea in the one
  connected mesh."""
  channel = '{name = "point_refinement", points = [[0.0, 32.5]], size = 5_000.0, growth = 0.01}'
  coarsening = '{name = "uniform", value = 200_000.0}' + (f", {channel}" if refined else "")
  config = channel_coastline / "mesh.toml"
  config.write_text(
    "[gmsh]\nverbosity = 0\n"
    f'[domain]\nfilepath = "{channel_coastline / "coast.shp"}"\ncurve_type = "polyline"\n'
    f"[coarsen_boundaries]\nfields = [{coarsening}]\n"
    '[[fields]]\nname = "uniform"\nvalue = 300_000.0\n'
    + (
      '[[fields]]\nname = "point_refinement"\npoints = [[0.0, 32.5]]\nsize = 10_000.0\ngrowth = 0.3\n'
      if refined
      else ""
    )
    + _graph_table(channel_coastline)
  )
  output = channel_coastline / "mesh.zarr"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  graph = read_mesh(output).mesh_graph
  lat, lon = cartesian_to_lat_lon(graph.vertices)
  in_sea = (np.abs(lat) < 4.5) & (lon > 15.5) & (lon < 24.5)
  assert in_sea.any() == refined
  if refined:
    # One mesh: the sea is connected to the ocean through the channel.
    senders, receivers = graph.edges
    num_vertices = len(graph.vertices)
    edges = scipy.sparse.coo_array((np.ones(len(senders)), (senders, receivers)), shape=(num_vertices, num_vertices))
    assert csgraph.connected_components(edges, directed=False)[0] == 1


def test_make_ocean_mesh_refuses_existing_output(coastline):
  """An existing output is refused before meshing without --overwrite, and even with it unless it is a graph store:
  writing deletes the output directory, so a mistyped OUTPUT_PATH must not lose another directory."""
  config = _write_config(coastline / "mesh.toml")
  output = coastline / "mesh.zarr"
  (output / "notes").mkdir(parents=True)
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output)])
  assert result.exit_code != 0 and "--overwrite" in result.output
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output), "--overwrite"])
  assert result.exit_code != 0 and "not a graph store" in result.output
  assert (output / "notes").is_dir()


def test_invalid_config_is_a_click_error(coastline):
  """Invalid settings are reported as a CLI error before anything is meshed or written."""
  config = _write_config(coastline / "mesh.toml", extra="unknown = 1\n")
  output = coastline / "mesh.zarr"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output)])
  assert result.exit_code != 0 and "Invalid configuration" in result.output
  assert not output.exists()


SHORE_FIELD = (
  '[[fields]]\nname = "shore_proximity"\nsampling = 50_000.0\n'
  "field_min = 0.0\nfield_max = 3_000_000.0\nsize_min = 500_000.0\nsize_max = 2_000_000.0\n"
)


def _mesh(coastline: pathlib.Path, name: str, extra: str = "") -> pathlib.Path:
  """Mesh the synthetic coastline with the test settings (plus extra TOML), into coastline / name.zarr."""
  # Paths are used as they are: the shapefile by its absolute path.
  extra = extra.replace('"coast.shp"', f'"{coastline / "coast.shp"}"')
  config = _write_config(coastline / f"{name}.toml", extra=extra)
  output = coastline / f"{name}.zarr"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output)])
  assert result.exit_code == 0, result.output
  return output


def test_the_size_fields_are_written_at_every_node(coastline):
  """With two fields, the graph store holds each at every node of the triangles, and the mesh size is their minimum."""
  output = _mesh(coastline, "two_fields", extra=SHORE_FIELD)
  mesh_data = read_mesh(output)
  sizes = read_size_fields(output)
  assert set(sizes) == {"uniform", "shore_proximity"} and mesh_data.mesh_size is not None
  for values in (*sizes.values(), mesh_data.mesh_size):
    assert values.shape == (len(mesh_data.mesh_graph.vertices),)
  np.testing.assert_allclose(sizes["uniform"], 1_000_000.0)
  np.testing.assert_allclose(mesh_data.mesh_size, np.minimum(sizes["uniform"], sizes["shore_proximity"]))


def test_distances_from_the_coast_are_from_the_coarsened_coastline(coastline):
  """The shore-proximity field measures the distance from the coastline that is meshed: an islet of about 33 km, which
  the 200 km coarsening removes, does not refine the ocean around it. Before 16 Dec 2026 the field read the shapefile
  again, so islands and seas left out of the mesh still refined it for up to field_max around them."""
  source = ogr.Open(str(coastline / "coast.shp"), update=1)
  layer = source.GetLayer()
  islet = ogr.Geometry(ogr.wkbLineString)
  for lon, lat in [(100.0, 0.0), (100.3, 0.0), (100.3, 0.3), (100.0, 0.3), (100.0, 0.0)]:
    islet.AddPoint_2D(lon, lat)
  feature = ogr.Feature(layer.GetLayerDefn())
  feature.SetField("featurecla", "Coastline")
  feature.SetGeometry(islet)
  layer.CreateFeature(feature)
  source = None  # Closes and writes the shapefile.
  output = _mesh(coastline, "islet", extra=SHORE_FIELD)
  vertices = np.asarray(read_mesh(output).mesh_graph.vertices, np.float64)
  islet_centre = lat_lon_to_cartesian(np.array([0.15]), np.array([100.15]))
  near = np.linalg.norm(vertices - islet_centre, axis=-1) < 2_000_000.0
  assert near.any()
  # The ring at 70°S is more than field_max (3,000 km) from these nodes: the field is size_max there.
  np.testing.assert_allclose(read_size_fields(output)["shore_proximity"][near], 2_000_000.0)


def test_the_msh_option_writes_the_mesh_for_gmsh(coastline):
  """--msh also writes the mesh in gmsh's format, for looking at it in gmsh, with its license and description: the
  triangles and nodes of the graph store, one surface per piece of the mesh (gmsh colours each its own), and nothing of the meshed geometry (the coastline's points,
  e.g. B-spline control points off the mesh, which gmsh would draw)."""
  import gmsh

  config = _write_config(coastline / "mesh.toml")
  output, msh = coastline / "mesh.zarr", coastline / "mesh.msh"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output), "--msh", str(msh), "--log-level", "warning"])
  assert result.exit_code == 0, result.output
  assert "A test license" in msh.read_text()
  mesh = read_mesh(output)
  gmsh.initialize()
  try:
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(str(msh))
    count, _ = face_components(mesh.mesh_graph.faces, len(mesh.mesh_graph.vertices))
    assert gmsh.model.getEntities() == [(2, surface) for surface in range(1, count + 1)]
    assert list(gmsh.model.mesh.getElementTypes()) == [2]
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    np.testing.assert_array_equal(tags[order], np.arange(1, len(mesh.mesh_graph.vertices) + 1))
    np.testing.assert_allclose(coordinates.reshape(-1, 3)[order], mesh.mesh_graph.vertices)
    _, nodes = gmsh.model.mesh.getElementsByType(2)
    written = {tuple(face) for face in nodes.reshape(-1, 3) - 1}
    assert written == {tuple(face) for face in mesh.mesh_graph.faces}
  finally:
    gmsh.finalize()
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(coastline / "other.zarr"), "--msh", str(msh)])
  assert result.exit_code != 0 and "--overwrite" in result.output


def _mesh_channel(coastline: pathlib.Path, seeds: str, coarsening: float, size: float) -> tuple[pathlib.Path, str]:
  """Mesh the channel coastline with seeds in latitude and longitude, a uniform coarsening and a uniform mesh size;
  the output file and the command's output (with the log: the command configures its own handler, which caplog does
  not see)."""
  config = coastline / "seeds.toml"
  config.write_text(
    "[gmsh]\nverbosity = 0\n"
    f'[domain]\nfilepath = "{coastline / "coast.shp"}"\ncurve_type = "polyline"\n'
    f'[coarsen_boundaries]\nx0 = {seeds}\nx0_projection = "equirectangular"\n'
    f'fields = [{{name = "uniform", value = {coarsening}}}]\n'
    f'[[fields]]\nname = "uniform"\nvalue = {size}\n' + _graph_table(coastline)
  )
  output = coastline / "seeds.zarr"
  result = CliRunner().invoke(make_ocean_mesh, [str(config), str(output), "--overwrite", "--log-level", "info"])
  assert result.exit_code == 0, result.output
  return output, result.output


def test_a_seed_in_an_enclosed_sea_meshes_it_as_a_piece_of_its_own(channel_coastline):
  """With a second seed in the inland sea, whose channel closes at the coarsening size, the sea is meshed as a second
  connected component instead of being lost, and the log lists both pieces; seeds are given as (latitude,
  longitude)."""
  output, log = _mesh_channel(channel_coastline, "[[90.0, 0.0], [0.0, 20.0]]", 200_000.0, 300_000.0)
  graph = read_mesh(output).mesh_graph
  count, labels = face_components(graph.faces, len(graph.vertices))
  lat, lon = cartesian_to_lat_lon(graph.vertices)
  in_sea = (np.abs(lat) < 4.5) & (lon > 15.5) & (lon < 24.5)
  assert count == 2 and in_sea.any()
  assert len(np.unique(labels[in_sea])) == 1 and labels[in_sea][0] != labels[np.argmax(lat)]
  assert "The mesh has 2 piece(s)" in log
  assert "A piece of the mesh has only" not in log and "not in the coarsened domain" not in log


def test_a_sea_smaller_than_the_mesh_size_is_one_triangle_with_a_warning(channel_coastline):
  """A seeded sea smaller than the mesh size is kept by seamsh as a single triangle (no interior node), which models
  may not support later: make-ocean-mesh logs a warning that gives its position."""
  output, log = _mesh_channel(channel_coastline, "[[90.0, 0.0], [0.0, 20.0]]", 200_000.0, 3_000_000.0)
  graph = read_mesh(output).mesh_graph
  _, labels = face_components(graph.faces, len(graph.vertices))
  faces_per_component = np.bincount(labels[graph.faces[:, 0]])
  assert faces_per_component[faces_per_component > 0].min() == 1
  assert "A piece of the mesh has only 1 triangle(s) and 3 nodes" in log


def test_a_seed_whose_sea_the_coarsening_loses_gives_a_warning(channel_coastline):
  """A coarsening size about the width of the seeded sea thins it to nothing: seamsh logs that the seed is not in the
  coarsened domain, and the ocean alone is meshed."""
  output, log = _mesh_channel(channel_coastline, "[[90.0, 0.0], [0.0, 20.0]]", 1_500_000.0, 3_000_000.0)
  assert "of x0 is not in the coarsened domain" in log
  graph = read_mesh(output).mesh_graph
  assert face_components(graph.faces, len(graph.vertices))[0] == 1


@pytest.mark.parametrize("optimize", [True, False])
def test_the_optimize_setting_reaches_seamsh(coastline, monkeypatch, optimize):
  """`mesh.optimize` is passed to seamsh.gmsh.mesh (gmsh's optimiser after meshing, on by default)."""
  import seamsh

  calls = []
  original = seamsh.gmsh.mesh

  def spy(*args, **kwargs):
    calls.append(kwargs)
    return original(*args, **kwargs)

  monkeypatch.setattr(seamsh.gmsh, "mesh", spy)
  _mesh(coastline, f"optimize_{optimize}", extra=f"[mesh]\noptimize = {str(optimize).lower()}\n")
  assert [call["optimize"] for call in calls] == [optimize]


def _hierarchy_config(coastline: pathlib.Path, levels: list[tuple[str, float, float, str]]) -> pathlib.Path:
  """A hierarchy config on the channel coastline: per level, its name, coarsening and mesh size, and seeds (TOML)."""
  text = f'[gmsh]\nverbosity = 0\n[domain]\nfilepath = "{coastline / "coast.shp"}"\ncurve_type = "polyline"\n'
  text += _graph_table(coastline)
  channel = '{name = "point_refinement", points = [[0.0, 32.5]], size = 5_000.0, growth = 0.01}'
  for name, coarsening, size, seeds in levels:
    refined = name == "fine"
    text += f'[[levels]]\nname = "{name}"\n'
    text += f'[levels.coarsen_boundaries]\nx0 = {seeds}\nx0_projection = "equirectangular"\n'
    text += f'fields = [{{name = "uniform", value = {coarsening}}}' + (f", {channel}]\n" if refined else "]\n")
    text += f'[[levels.fields]]\nname = "uniform"\nvalue = {size}\n'
    if refined:
      text += '[[levels.fields]]\nname = "point_refinement"\npoints = [[0.0, 32.5]]\nsize = 10_000.0\ngrowth = 0.3\n'
  path = coastline / "hierarchy.toml"
  path.write_text(text)
  return path


def test_gmsh_files_are_named_after_the_levels():
  """One mesh goes to the --msh path itself; each level of a hierarchy to `<stem>_<name>.msh`, or, without a name, to
  `<stem>_level<number>.msh`."""
  level = {
    "coarsen_boundaries": {"fields": [{"name": "uniform", "value": 1e6}]},
    "fields": [{"name": "uniform", "value": 1e6}],
  }
  levels = [LevelConfig.model_validate({**level, "name": "50km"}), LevelConfig.model_validate(level)]
  path = pathlib.Path("out/mesh.msh")
  assert msh_paths(path, levels[:1]) == [path]
  assert msh_paths(path, levels) == [pathlib.Path("out/mesh_50km.msh"), pathlib.Path("out/mesh_level1.msh")]


def _msh_triangles_per_surface(path: pathlib.Path) -> list[int]:
  """The number of triangles of each surface of a gmsh file, in the order of the surfaces."""
  import gmsh

  gmsh.initialize()
  try:
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(str(path))
    return [len(gmsh.model.mesh.getElementsByType(2, tag)[0]) for _, tag in gmsh.model.getEntities(2)]
  finally:
    gmsh.finalize()


def test_one_config_makes_a_hierarchy(channel_coastline):
  """A config with levels makes every mesh from one coastline and writes them, with the links, to one file: the fine
  level keeps the channel open (one connected ocean), the coarse one coarsens the coastline at its own size, so the
  sea is a piece of its own, kept by its seed, and the channel's fine vertices are not decoded from it; with --msh each
  level gets a gmsh file, named after the level, with one surface per piece."""
  config = _hierarchy_config(
    channel_coastline,
    [("fine", 200_000.0, 300_000.0, "[[90.0, 0.0]]"), ("coarse", 400_000.0, 800_000.0, "[[90.0, 0.0], [0.0, 20.0]]")],
  )
  output, msh = channel_coastline / "hierarchy.zarr", channel_coastline / "hierarchy.msh"
  arguments = [str(config), str(output), "--msh", str(msh), "--log-level", "warning"]
  result = CliRunner().invoke(make_ocean_mesh, arguments)
  assert result.exit_code == 0, result.output
  graphs = read_graph_store(output)
  assert graphs.num_levels == 2
  fine, coarse = (mesh.mesh_graph for mesh in graphs.meshes)
  assert face_components(fine.faces, len(fine.vertices))[0] == 1
  assert face_components(coarse.faces, len(coarse.vertices))[0] == 2
  assert len(fine.vertices) > len(coarse.vertices)
  # The coarse mesh decodes to the fine vertices, 3 edges each, with weights summing to 1, except the few in the channel
  # that the coarse mesh closes (too far from its faces).
  decoder = graphs.decoders[1]
  assert decoder.weights is not None and np.allclose(decoder.weights.reshape(-1, 3).sum(axis=1), 1.0)
  decoded = decoder.receivers[::3]
  np.testing.assert_array_equal(decoder.receivers, np.repeat(decoded, 3))
  assert np.all(np.diff(decoded) > 0) and 0 < len(fine.vertices) - len(decoded) < 0.05 * len(fine.vertices)
  assert decoder.senders.max() < len(coarse.vertices)
  assert sorted(path.name for path in channel_coastline.glob("hierarchy_*.msh")) == [
    "hierarchy_coarse.msh",
    "hierarchy_fine.msh",
  ]
  # In the gmsh file of the coarse level the ocean and the sea are surfaces of their own (gmsh colours them apart),
  # the larger first.
  triangles = _msh_triangles_per_surface(channel_coastline / "hierarchy_coarse.msh")
  assert len(triangles) == 2 and triangles[0] > triangles[1] and sum(triangles) == len(coarse.faces)
  # The outputs exist: a second run needs --overwrite, also for the per-level gmsh files.
  result = CliRunner().invoke(make_ocean_mesh, arguments)
  assert result.exit_code != 0 and "--overwrite" in result.output


def test_the_levels_of_a_hierarchy_must_be_finest_first(channel_coastline):
  """Levels given coarsest first are refused after meshing, with their vertex counts, and nothing is written (neither
  the graph store nor the gmsh files of --msh, so that a corrected run needs no --overwrite)."""
  config = _hierarchy_config(
    channel_coastline,
    [("coarse", 400_000.0, 800_000.0, "[[90.0, 0.0]]"), ("fine", 200_000.0, 300_000.0, "[[90.0, 0.0]]")],
  )
  output = channel_coastline / "reversed.zarr"
  arguments = [str(config), str(output), "--msh", str(channel_coastline / "reversed.msh"), "--log-level", "warning"]
  result = CliRunner().invoke(make_ocean_mesh, arguments)
  assert result.exit_code != 0 and "finest first" in result.output
  assert not output.exists() and not list(channel_coastline.glob("reversed*.msh"))
