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
"""Tests of the settings of the ocean mesh generator (mesh_config.py) and of the shipped mesh configs (no mesh
generator needed: mesh generation is tested in test_ocean_mesh.py)."""

import pathlib

import pytest
from pydantic import ValidationError

from mobydick import cli_utils
from mobydick.mesh_config import (
  IcosahedralMeshConfig,
  MeshGenerationConfig,
  ShoreProximityFieldConfig,
  field_arguments,
)

MESH_CONFIGS = pathlib.Path(__file__).parents[1] / "configs" / "mesh"
UNIFORM_COARSENING = {"name": "uniform", "value": 200_000.0}
GRAPH = {"mask": "/data/mask", "radius_query_fraction_edge_length": 0.6, "decoder_circumradius_factor": 1.5}
MINIMAL = {
  "graph": GRAPH,
  "domain": {"filepath": "coast.shp"},
  "coarsen_boundaries": {"fields": [UNIFORM_COARSENING]},
  "fields": [{"name": "uniform", "value": 1_000_000.0}],
}


REFINEMENT = {"name": "point_refinement", "points": [[41.12, 29.07]], "size": 250.0, "growth": 0.02}


def _settings(**changes) -> dict:
  return {**MINIMAL, **changes}


def test_defaults():
  """Defaults: the gmsh options and smoothness used before they were configurable, one seed at the North Pole."""
  configs = MeshGenerationConfig.model_validate(MINIMAL)
  assert (configs.gmsh.verbosity, configs.gmsh.algorithm, configs.gmsh.msh_file_version) == (2, 6, 4.1)
  assert configs.mesh.smoothness == 0.3 and configs.mesh.optimize and configs.mesh.small_component_max_faces == 3
  assert configs.model_name == "OceanMesh"
  assert configs.domain.physical_name_field == "featurecla" and configs.domain.curve_type == "bspline"
  assert (
    configs.mesh_levels()[0].coarsen_boundaries.x0 == [(0.0, 0.0)]
    and configs.mesh_levels()[0].coarsen_boundaries.x0_projection == "stereographic"
  )


@pytest.mark.parametrize(
  ("x0", "expected"),
  [([1.0, 2.0], [(1.0, 2.0)]), ([[1.0, 2.0]], [(1.0, 2.0)]), ([[90, 0], [43.5, 34.0]], [(90.0, 0.0), (43.5, 34.0)])],
  ids=["one_point", "list_of_one", "two_points"],
)
def test_seeds_are_one_point_or_a_list(x0, expected):
  """`coarsen_boundaries.x0` takes one point, as before seamsh accepted several, or a list of points: either way a
  list of points."""
  coarsening = {"fields": [UNIFORM_COARSENING], "x0": x0, "x0_projection": "equirectangular"}
  configs = MeshGenerationConfig.model_validate(_settings(coarsen_boundaries=coarsening))
  assert configs.mesh_levels()[0].coarsen_boundaries.x0 == expected


@pytest.mark.parametrize(
  ("x0", "projection"),
  [
    ([], "stereographic"),
    ([[1.0]], "stereographic"),
    ([[1.0, 2.0, 3.0]], "stereographic"),
    ([True, False], "stereographic"),
    ([[95.0, 20.0]], "equirectangular"),
    ([[0.0, 0.0]], "cartesian"),
  ],
  ids=["empty", "one_coordinate", "three_coordinates", "booleans", "latitude_out_of_range", "cartesian"],
)
def test_invalid_seeds_are_rejected(x0, projection):
  """At least one seed is needed, each a pair of numbers (not booleans); equirectangular seeds are a (latitude,
  longitude) in range; only stereographic and equirectangular coordinates are seeds (cartesian points have three)."""
  coarsening = {"fields": [UNIFORM_COARSENING], "x0": x0, "x0_projection": projection}
  with pytest.raises(ValidationError):
    MeshGenerationConfig.model_validate(_settings(coarsen_boundaries=coarsening))


def test_equirectangular_seeds_are_latitude_then_longitude():
  """Seeds in degrees are (latitude, longitude), as the points of point_refinement fields, and reach seamsh in the axis
  order of the equirectangular CRS (longitude, latitude); stereographic seeds are passed as given."""
  coarsening = {"fields": [UNIFORM_COARSENING], "x0": [[90.0, 0.0], [43.5, 34.0]], "x0_projection": "equirectangular"}
  configs = MeshGenerationConfig.model_validate(_settings(coarsen_boundaries=coarsening))
  assert configs.mesh_levels()[0].coarsen_boundaries.seeds() == [(0.0, 90.0), (34.0, 43.5)]
  stereographic = MeshGenerationConfig.model_validate(MINIMAL).mesh_levels()[0].coarsen_boundaries
  assert stereographic.seeds() == [(0.0, 0.0)]


# A seed in the Black Sea (latitude, longitude), as in the hierarchy configs.
BLACK_SEA_SEED = (43.5, 34.0)


@pytest.mark.parametrize(
  "path", sorted(set(MESH_CONFIGS.glob("*.toml")) - set(MESH_CONFIGS.glob("icosahedral_*.toml"))), ids=lambda p: p.name
)
def test_shipped_configs_are_valid(path):
  """Every shipped ocean mesh config validates, a uniform config's name and description give its value in km, and the
  meshes keep the Black Sea: a single mesh refines the coastline at the Turkish straits and Kerch, so that the Black
  Sea is part of the ocean; every level of a hierarchy has a seed in it (a piece of its own) and a uniform field
  giving the level's size."""
  configs = cli_utils.read_configs(path, schema=MeshGenerationConfig)
  levels = configs.mesh_levels()
  if path.name.startswith("uniform_") and path.stem.endswith("km"):
    (field,) = [field for field in levels[0].fields if field.name == "uniform"]
    km = int(path.stem.removeprefix("uniform_").removesuffix("km"))
    assert field.value == km * 1000
    assert f"value of {km} km" in " ".join(configs.description.split())
  # Paths are container paths, used as they are; every model's grid is the training mask, with the encoder radius of
  # the production model.
  assert configs.domain.filepath.startswith("/data/")
  assert configs.graph.mask == "/data/mask" and configs.graph.radius_query_fraction_edge_length == 0.6
  if len(levels) == 1:
    for fields in (levels[0].coarsen_boundaries.fields, levels[0].fields):
      (refinement,) = [field for field in fields if field.name == "point_refinement"]
      assert len(refinement.points) == 3
    (coarsening,) = [field for field in levels[0].coarsen_boundaries.fields if field.name == "uniform"]
    assert coarsening.value == 10_000.0
    assert "Black Sea" in configs.description
  else:
    for level in levels:
      assert BLACK_SEA_SEED in level.coarsen_boundaries.x0, level.name
      assert [field.name for field in level.fields].count("uniform") == 1, level.name


@pytest.mark.parametrize("path", sorted(MESH_CONFIGS.glob("icosahedral_*.toml")), ids=lambda path: path.name)
def test_shipped_icosahedral_configs_are_valid(path):
  """Every shipped icosahedral mesh config validates, and its name and description give its number of refinements."""
  configs = cli_utils.read_configs(path, schema=IcosahedralMeshConfig)
  assert configs.splits == int(path.stem.removeprefix("icosahedral_"))
  assert f"refined {configs.splits} times" in " ".join(configs.description.split())
  assert configs.license
  assert configs.graph.mask == "/data/mask" and configs.graph.radius_query_fraction_edge_length == 0.6


@pytest.mark.parametrize(
  ("settings", "message"),
  [
    (_settings(unknown=1), "Extra inputs"),
    (_settings(domain={"filepath": "coast.shp", "sampling": 5000.0}), "Extra inputs"),
    (_settings(domain={"filepath": "coast.gpkg"}), "shapefile"),
    (_settings(domain={"filepath": "coast.shp", "curve_type": "spiral"}), "curve_type"),
    (_settings(fields=[]), "at least 1"),
    (_settings(fields=[{"name": "constant", "value": 1.0}]), "name"),
    (_settings(fields=[{"name": "uniform", "value": -1.0}]), "greater than 0"),
    (_settings(fields=[{"name": "uniform", "value": 1.0}, {"name": "uniform", "value": 2.0}]), "repeated"),
    (_settings(coarsen_boundaries={"fields": []}), "at least 1"),
    (_settings(coarsen_boundaries={"fields": [{"name": "uniform", "value": 0.0}]}), "greater than 0"),
    (
      _settings(coarsen_boundaries={"fields": [UNIFORM_COARSENING], "x0_projection": "mercator"}),
      "x0_projection",
    ),
    (_settings(gmsh={"algorithm": 0}), "greater than or equal to 1"),
    (
      _settings(
        coarsen_boundaries={"fields": [UNIFORM_COARSENING, {**REFINEMENT, "points": [[95.0, 0.0]]}]},
      ),
      "latitude",
    ),
    (_settings(coarsen_boundaries={"fields": [{**REFINEMENT, "points": []}]}), "at least 1"),
    (_settings(coarsen_boundaries={"fields": [REFINEMENT, REFINEMENT]}), "repeated"),
    ({key: value for key, value in MINIMAL.items() if key != "graph"}, "graph"),
    (_settings(graph={"mask": "/data/mask"}), "radius_query_fraction_edge_length"),
    (_settings(graph={**GRAPH, "radius_query_fraction_edge_length": 0.0}), "greater than 0"),
  ],
)
def test_invalid_settings(settings, message):
  """Unknown keys, a non-shapefile domain, missing or repeated fields and out-of-range values are rejected."""
  with pytest.raises(ValidationError, match=message):
    MeshGenerationConfig.model_validate(settings)


SHORE = {"name": "shore_proximity", "filepath": "coast.shp", "sampling": 5000.0, "field_min": 0.0}
BATHYMETRY = {"name": "bathymetry", "filepath": "static", "var_name": "deptho"}


@pytest.mark.parametrize(
  ("field", "message"),
  [
    ({**SHORE, "field_max": 500_000.0, "size_min": 2.0, "size_max": 1.0}, "must not exceed size_max"),
    ({**SHORE, "field_max": 0.0, "size_min": 1.0, "size_max": 2.0}, "greater than 0"),
    (
      {**SHORE, "field_min": 600_000.0, "field_max": 500_000.0, "size_min": 1.0, "size_max": 2.0},
      "less than field_max",
    ),
    ({**BATHYMETRY, "q_low": 0.9, "q_high": 0.1, "size_min": 1.0, "size_max": 2.0}, "less than q_high"),
    ({**BATHYMETRY, "q_high": 1.5, "size_min": 1.0, "size_max": 2.0}, "less than or equal to 1"),
    ({**BATHYMETRY, "size_min": 1.0}, "size_max"),
  ],
)
def test_invalid_field_settings(field, message):
  """Bounded fields need size_min <= size_max; distances and quantiles must be ordered and in range."""
  with pytest.raises(ValidationError, match=message):
    MeshGenerationConfig.model_validate(_settings(fields=[field]))


def test_field_arguments():
  """A field's keyword arguments exclude its name, and its file path is used as it is (a container path)."""
  field = ShoreProximityFieldConfig.model_validate(
    {**SHORE, "filepath": "/data/geometry/coast.shp", "field_max": 500_000.0, "size_min": 1.0, "size_max": 2.0}
  )
  arguments = field_arguments(field)
  assert "name" not in arguments
  assert arguments["filepath"] == "/data/geometry/coast.shp"


def test_one_mesh_or_a_hierarchy():
  """A config describes one mesh (coarsen_boundaries and fields) or a hierarchy (levels, at least two), not both and
  not neither; mesh_levels() gives the meshes to make in either form. Level names name the gmsh files of --msh, so
  they fit in a file name and are unique, ignoring case (file systems may) and counting the default level<number> of
  a level without a name, so that no level's gmsh file overwrites another's."""
  level = {"coarsen_boundaries": {"fields": [UNIFORM_COARSENING]}, "fields": [{"name": "uniform", "value": 1e6}]}
  hierarchy = {"graph": GRAPH, "domain": {"filepath": "coast.shp"}, "levels": [{**level, "name": "fine"}, level]}
  configs = MeshGenerationConfig.model_validate(hierarchy)
  assert [level.name for level in configs.mesh_levels()] == ["fine", ""]
  assert len(MeshGenerationConfig.model_validate(MINIMAL).mesh_levels()) == 1
  for settings, message in (
    ({**MINIMAL, "levels": hierarchy["levels"]}, "not both"),
    ({"graph": GRAPH, "domain": {"filepath": "coast.shp"}}, "either"),
    ({**hierarchy, "levels": [level]}, "at least 2"),
    ({**hierarchy, "levels": [{**level, "name": "fine"}, {**level, "name": "fine"}]}, "names of the levels must be"),
    ({**hierarchy, "levels": [{**level, "name": "fine"}, {**level, "name": "FINE"}]}, "names of the levels must be"),
    ({**hierarchy, "levels": [{**level, "name": "level1"}, level]}, "names of the levels must be"),
    ({**hierarchy, "levels": [{**level, "name": "../fine"}, level]}, "should match pattern"),
    (
      {"graph": GRAPH, "domain": {"filepath": "coast.shp"}, "fields": MINIMAL["fields"]},
      "both coarsen_boundaries and fields",
    ),
  ):
    with pytest.raises(ValidationError, match=message):
      MeshGenerationConfig.model_validate(settings)
