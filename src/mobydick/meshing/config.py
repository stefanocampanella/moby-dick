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
"""Validated settings of moby-dick make-ocean-mesh: the coastline, its coarsening, the size fields and the levels of a
hierarchy. Pydantic only: importing it loads no gmsh or seamsh."""

import numbers
from typing import Annotated, Any, Literal, Self

from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  NonNegativeFloat,
  NonNegativeInt,
  PositiveFloat,
  field_validator,
  model_validator,
)

from mobydick.config import DataPath
from mobydick.graphs.config import GraphConfig

CurveType = Literal["polyline", "strictpolyline", "spline", "bspline"]


class GmshConfig(BaseModel):
  """gmsh options set before meshing."""

  model_config = ConfigDict(extra="forbid")

  verbosity: int = Field(default=2, ge=0, le=99, description="General.Verbosity")
  algorithm: int = Field(default=6, ge=1, description="Mesh.Algorithm (6: Frontal-Delaunay)")
  msh_file_version: float = Field(default=4.1, gt=0, description="Mesh.MshFileVersion")


class MesherConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  smoothness: PositiveFloat = Field(default=0.3, description="Gradation of the mesh size, passed to seamsh")
  optimize: bool = Field(
    default=True,
    description="Optimize the triangles after meshing (gmsh's Relocate2D, seamsh.gmsh.mesh's default): node positions "
    "change, the worst triangles improve",
  )
  small_component_max_faces: NonNegativeInt = Field(
    default=3,
    description="Connected components of the mesh with at most this many faces are logged as warnings (e.g. an "
    "enclosed sea meshed as one triangle: lower the mesh size there to resolve it); 0: no check",
  )


class DomainConfig(BaseModel):
  """Coastline shapefile bounding the ocean, its curve names and type. Paths, here and in the fields, are relative to
  the data directory (moby-dick --data-dir) unless absolute."""

  model_config = ConfigDict(extra="forbid")

  filepath: DataPath
  physical_name_field: str = "featurecla"
  curve_type: CurveType = "bspline"

  @model_validator(mode="after")
  def check_shapefile(self) -> Self:
    if not self.filepath.endswith(".shp"):
      raise ValueError(f"domain.filepath must be a shapefile (.shp), got {self.filepath}")
    return self


class _BoundedFieldConfig(BaseModel):
  """A field interpolating between size_min and size_max (meters) according to a criterion."""

  model_config = ConfigDict(extra="forbid")

  size_min: PositiveFloat
  size_max: PositiveFloat

  @model_validator(mode="after")
  def check_sizes(self) -> Self:
    if self.size_min > self.size_max:
      raise ValueError(f"size_min ({self.size_min}) must not exceed size_max ({self.size_max})")
    return self


class UniformFieldConfig(BaseModel):
  model_config = ConfigDict(extra="forbid")

  name: Literal["uniform"]
  value: PositiveFloat = Field(description="Mesh size, in meters")


class ShoreProximityFieldConfig(_BoundedFieldConfig):
  """size_min at field_min from the coast, growing linearly to size_max at field_max or farther (meters). The coast
  is the coastline of the domain: the coarsened one in the mesh's fields (without the islands and seas the coarsening
  removes), the domain's own in the coarsening's."""

  name: Literal["shore_proximity"]
  sampling: PositiveFloat = Field(description="Sampling distance of the coastline for the distance field")
  field_min: NonNegativeFloat
  field_max: PositiveFloat

  @model_validator(mode="after")
  def check_distances(self) -> Self:
    if self.field_min >= self.field_max:
      raise ValueError(f"field_min ({self.field_min}) must be less than field_max ({self.field_max})")
    return self


class _RasterFieldConfig(_BoundedFieldConfig):
  """A field from a gridded variable, between its q_low and q_high quantiles."""

  filepath: DataPath
  var_name: str
  q_low: float = Field(default=0.0, ge=0, le=1)
  q_high: float = Field(default=1.0, ge=0, le=1)
  longitude_dim: str = "lon"
  latitude_dim: str = "lat"

  @model_validator(mode="after")
  def check_quantiles(self) -> Self:
    if self.q_low >= self.q_high:
      raise ValueError(f"q_low ({self.q_low}) must be less than q_high ({self.q_high})")
    return self


class BathymetryFieldConfig(_RasterFieldConfig):
  """Size growing with the square root of the depth."""

  name: Literal["bathymetry"]


class BathymetryHessianFieldConfig(_RasterFieldConfig):
  """Size from the inverse square root of the norm of the Hessian of the depth."""

  name: Literal["bathymetry_hessian"]
  eps: PositiveFloat = 1.0e-5
  spline_kwargs: dict[str, Any] | None = None
  filter_kwargs: dict[str, Any] | None = None


class PointRefinementFieldConfig(BaseModel):
  """`size` at the points, growing by `growth` meters per meter of distance from the nearest one (straight line
  through the Earth, close to the distance on the surface near the points). Combined with the other fields by the
  minimum, it refines only around the points, e.g. at straits narrower than the other fields' size."""

  model_config = ConfigDict(extra="forbid")

  name: Literal["point_refinement"]
  points: list[tuple[float, float]] = Field(min_length=1, description="(latitude, longitude) of the points, degrees")
  size: PositiveFloat = Field(description="Size at the points, in meters")
  growth: NonNegativeFloat = Field(description="Growth of the size with the distance from the nearest point (m/m)")

  @model_validator(mode="after")
  def check_points(self) -> Self:
    for lat, lon in self.points:
      if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 360.0):
        raise ValueError(f"point ({lat}, {lon}) is not a (latitude, longitude) in degrees")
    return self


FieldConfig = Annotated[
  UniformFieldConfig
  | ShoreProximityFieldConfig
  | BathymetryFieldConfig
  | BathymetryHessianFieldConfig
  | PointRefinementFieldConfig,
  Field(discriminator="name"),
]


def _check_unique_field_types(fields: list[FieldConfig], what: str) -> None:
  """Each field type at most once: the fields are kept by type name (`CompositeMeshSizeField.fields`; for the mesh,
  each is also written as a size field named after it), so a second field of a type would silently replace the
  first."""
  names = [field.name for field in fields]
  if duplicates := sorted({name for name in names if names.count(name) > 1}):
    raise ValueError(f"Each {what} field type may appear once, repeated: {duplicates}")


class CoarsenBoundariesConfig(BaseModel):
  """Coarsening of the coastline (seamsh.geometry.coarsen_boundaries): the coastline is resampled at the minimum of
  `fields`, and only the water reachable from `x0` is kept. The water spreads across a gap between two shores only
  where the gap is wider than this size: straits narrower than it close, and the basins behind them are lost (e.g. the
  Black Sea at 10 km), unless a field refines the size there."""

  model_config = ConfigDict(extra="forbid")

  fields: list[FieldConfig] = Field(
    min_length=1, description="Size fields (e.g. uniform 10 km, point_refinement at straits), combined by the minimum"
  )
  x0: list[tuple[float, float]] = Field(
    default=[(0.0, 0.0)],
    min_length=1,
    description="Seeds: points inside the domain, one point or a list of points. The water reachable from any of them "
    "is kept, so a seed in an enclosed sea keeps the sea (as a separate piece of the mesh when its straits close). A "
    "seed on land meshes that land, without a warning (the coastline is only a line): check the pieces logged after "
    "meshing",
  )
  x0_projection: Literal["stereographic", "equirectangular"] = Field(
    default="stereographic",
    description="Coordinates of x0: stereographic metres (the North Pole is (0, 0)), or equirectangular: (latitude, "
    "longitude) in degrees, in the order of the point_refinement fields' points",
  )

  @field_validator("x0", mode="before")
  @classmethod
  def _one_point_is_a_list(cls, x0: Any) -> Any:
    # A single point, (x, y), as before seamsh accepted several.
    def is_number(c: Any) -> bool:
      return isinstance(c, numbers.Real) and not isinstance(c, bool)

    if isinstance(x0, (list, tuple)) and len(x0) == 2 and all(is_number(c) for c in x0):
      return [x0]
    return x0

  @model_validator(mode="after")
  def check_field_names(self) -> Self:
    _check_unique_field_types(self.fields, "coarsening")
    return self

  @model_validator(mode="after")
  def check_seeds(self) -> Self:
    if self.x0_projection == "equirectangular":
      for lat, lon in self.x0:
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 360.0):
          raise ValueError(f"seed ({lat}, {lon}) is not a (latitude, longitude) in degrees")
    return self

  def seeds(self) -> list[tuple[float, float]]:
    """The seeds in the axis order of their projection (`gis_utils.CRSRegistry`): equirectangular seeds are given as
    (latitude, longitude), and its axes are longitude, then latitude."""
    if self.x0_projection == "equirectangular":
      return [(lon, lat) for lat, lon in self.x0]
    return list(self.x0)


class LevelConfig(BaseModel):
  """One mesh of a hierarchy: its coastline coarsening (with its own seeds) and its size fields."""

  model_config = ConfigDict(extra="forbid")

  name: str = Field(
    default="",
    pattern=r"^[A-Za-z0-9_.-]*$",
    description="A label for the logs and for the level's gmsh file of --msh (<stem>_<name>.msh; without a name "
    "<stem>_level<number>.msh), e.g. 120km",
  )
  coarsen_boundaries: CoarsenBoundariesConfig
  fields: list[FieldConfig] = Field(min_length=1)

  @model_validator(mode="after")
  def check_field_names(self) -> Self:
    _check_unique_field_types(self.fields, "mesh")
    return self


class MeshGenerationConfig(BaseModel):
  """Settings of moby-dick make-ocean-mesh: one mesh (`coarsen_boundaries` and `fields`) or a hierarchy (`levels`,
  finest first, each with its own coarsening and fields), meshed from one coastline and written, with the grid and
  the graphs of `graph`, to one graph store. The target mesh size of a mesh is the minimum of its fields."""

  model_config = ConfigDict(extra="forbid")

  description: str = ""
  license: str = ""
  model_name: str = Field(default="OceanMesh", description="Name of the gmsh model (in the .msh file of --msh)")
  graph: GraphConfig
  gmsh: GmshConfig = Field(default_factory=GmshConfig)
  mesh: MesherConfig = Field(default_factory=MesherConfig)
  domain: DomainConfig
  coarsen_boundaries: CoarsenBoundariesConfig | None = Field(default=None, description="One mesh: its coarsening")
  fields: list[FieldConfig] | None = Field(default=None, min_length=1, description="One mesh: its size fields")
  levels: list[LevelConfig] | None = Field(
    default=None,
    min_length=2,
    description="A hierarchy, finest first, each level with its own coastline coarsening (and seeds for the seas to "
    "keep) and size fields. The names (level<number> for a level without one) are unique, ignoring case",
  )

  @model_validator(mode="after")
  def check_one_form(self) -> Self:
    single = self.coarsen_boundaries is not None or self.fields is not None
    if single == (self.levels is not None):
      raise ValueError("give either coarsen_boundaries and fields (one mesh) or levels (a hierarchy), not both")
    if single and (self.coarsen_boundaries is None or self.fields is None):
      raise ValueError("one mesh needs both coarsen_boundaries and fields")
    if self.fields is not None:
      _check_unique_field_types(self.fields, "mesh")
    # The stems of the levels' gmsh files (as `ocean_mesh.msh_paths` names them), compared without case, as
    # file systems may ignore it: a level named `level1` and an unnamed second level would share a file.
    stems = [level.name or f"level{number}" for number, level in enumerate(self.levels or [])]
    if len({stem.casefold() for stem in stems}) != len(stems):
      raise ValueError(
        f"the names of the levels must be unique, also ignoring case and the default level<number> of a level without "
        f"a name (they name the gmsh files), not {stems}"
      )
    return self

  def mesh_levels(self) -> list[LevelConfig]:
    """The meshes to make, finest first: the levels of a hierarchy, or the one mesh."""
    if self.levels is not None:
      return list(self.levels)
    assert self.coarsen_boundaries is not None and self.fields is not None
    return [LevelConfig(coarsen_boundaries=self.coarsen_boundaries, fields=self.fields)]


def field_arguments(field: BaseModel) -> dict[str, Any]:
  """Keyword arguments of a field's class (mobydick.meshing.size_fields.FieldsRegistry)."""
  return field.model_dump(exclude={"name"})
