# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Spilhaus mesh projection

# %%
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import pathlib
import platform

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import gmsh
import matplotlib.pyplot as plt
import numpy as np

from mobydick.cli_utils import read_configs
from mobydick.geospatial_mesh_utils import CompositeMeshSizeField, read_mesh
from mobydick.gis_utils import equirectangular_crs
from mobydick.mesh_config import MeshGenerationConfig
from mobydick.mesh_graph import mesh_to_latlon
from mobydick.plot_utils import get_line_collection

# %%
save_figures = True

if platform.node().endswith("leonardo.local"):
  data_dir = pathlib.Path("/leonardo_scratch/large/userexternal/scampane/xcast/data")
  configs_dir = pathlib.Path("/leonardo_scratch/fast/userexternal/scampane/xcast/configs")
  output_dir = pathlib.Path("/leonardo_scratch/large/userexternal/scampane/xcast/notebooks/outputs")
else:
  data_dir = pathlib.Path("../data")
  configs_dir = pathlib.Path("../configs")
  output_dir = pathlib.Path("outputs")

# %%
import xarray as xr

from mobydick.gis_utils import wrap_longitude

# %%
ds = xr.open_dataset("../data/dataset/glorys12_static_res-0p0625_levels-10.zip", engine="zarr")

# %%
ds = ds.map(wrap_longitude)

# %%
ds

# %%
fig = plt.figure(dpi=150, figsize=(8, 8))

ax = fig.add_subplot(1, 1, 1, projection=ccrs.Spilhaus())
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="black")
)

ax.imshow(ds["deptho"], origin="lower", transform=ccrs.PlateCarree(), cmap="bwr")

# %%
fig.savefig("spillhaus.png", bbox_inches="tight", pad_inches=0)

# %%
gmsh.initialize()
gmsh.option.set_number("General.Verbosity", 3)

# %%
# Build mesh size field
mesh_configs_path = configs_dir / "mesh/lambrechts_mini.toml"
mesh_configs = read_configs(mesh_configs_path, schema=MeshGenerationConfig)
mesh_size = CompositeMeshSizeField(mesh_configs.fields, prefix=data_dir.parent)

# %%
latitudes = np.linspace(90, -90.0, num=721)
latitudes_excluding_south_pole = latitudes[~np.isclose(latitudes, -90.0)]
longitudes = np.linspace(-180, 180, num=1440)
grid_lons, grid_lats = np.meshgrid(longitudes, latitudes_excluding_south_pole, indexing="ij")
grid_lonlats = np.stack([grid_lons.reshape(-1), grid_lats.reshape(-1)], axis=-1)

# %%
grid_lonlats

# %%
mesh_size_values = mesh_size.mesh_size_3d(grid_lonlats, equirectangular_crs)
mesh_size_values = mesh_size_values.reshape(len(longitudes), len(latitudes_excluding_south_pole))
mesh_size_values = mesh_size_values.transpose()
mesh_size_values

# %%
ocean_mesh, mesh_size_at_nodes = read_mesh(data_dir / "geometry/lambrechts_mini.msh", "MeshSize")

# %%
fig = plt.figure(dpi=300)

ax = fig.add_subplot(1, 1, 1, projection=ccrs.Spilhaus())
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="grey")
)
mesh_wgs_graph = mesh_to_latlon(ocean_mesh)

latitudes, longitudes = mesh_wgs_graph.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="green",
  s=2.0,
  zorder=2,
  alpha=0.0,
  transform=ccrs.PlateCarree(),
)
ax.imshow(mesh_size_values, origin="upper", transform=ccrs.PlateCarree(), cmap="seismic")
lc = get_line_collection(mesh_wgs_graph, linewidths=0.16, colors="green", transform=ccrs.Geodetic())
ax.add_collection(lc)

# %%
if save_figures:
  fig.savefig(output_dir / "mesh_spilhaus.png")
