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
"""The coastline of the meshes: read from a shapefile and coarsened at the size of a mesh, keeping the seas reachable
from its seeds."""

import pathlib
from collections.abc import Iterable, Sequence

import seamsh

from mobydick.geometry.gis import CRSName, CRSRegistry, stereographic_crs
from mobydick.meshing.config import FieldConfig
from mobydick.meshing.size_fields import CompositeMeshSizeField


def load_domain(path: pathlib.Path, physical_name_field: str = "featurecla", curve_type: str = "bspline"):
  """The coastline of a shapefile as a seamsh domain, in the stereographic projection of the meshes."""
  if not path.name.endswith(".shp"):
    raise ValueError(f"Path must be a shapefile, got {path}")
  domain = seamsh.geometry.Domain(projection=stereographic_crs)
  domain.add_boundary_curves_shp(str(path), physical_name_field, getattr(seamsh.geometry.CurveType, curve_type.upper()))
  return domain


def coarsen_boundaries(
  domain: seamsh.geometry.Domain,
  fields: Iterable[FieldConfig],
  x0: Sequence[tuple[float, float]] | tuple[float, float] = ((0.0, 0.0),),
  x0_projection_name: CRSName = "stereographic",
):
  """Creates a new Domain with the same projection and coarsened boundaries: resampled at the minimum of `fields`,
  keeping the water reachable from any point of x0 (one point or several, see mobydick.meshing.config.CoarsenBoundariesConfig).
  seamsh logs a warning for each point whose basin the coarsening loses. A single uniform field gives exactly the
  coarsening of the configs with one size (the minimum of one field is that field)."""
  x0_projection = CRSRegistry[x0_projection_name]
  size = CompositeMeshSizeField(fields, domain)
  return seamsh.geometry.coarsen_boundaries(domain, x0=x0, x0_projection=x0_projection, mesh_size=size)
