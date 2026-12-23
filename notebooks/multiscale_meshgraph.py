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
# # Ocean MultiScale MeshGraph
#
# In this notebook different meshes for the data-driven model under development are explored. The first is the icosahedral multi-mesh used by GraphCast as is, the second is a masked version of the previous, finally, a hierarchical triangle mesh obtained with `seamsh` has been considered.
#
# In future revisions it should include also a display of mesh size fields, including those based on statistics (the one using average SST interpolation error estimate or the one using the Courant condition).

# %%
# SPDX-FileCopyrightText: 2025 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import pathlib
import platform

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray
from geopy.geocoders import Nominatim

from mobydick import mesh_connectivity, mesh_graph, ocean_mesh_utils, plot_utils

# %%
save_figures = True

output_dir = pathlib.Path("outputs/multiscale_meshgraph")
if not output_dir.exists():
  output_dir.mkdir(parents=True)

# %%
# The zoom-ins will be around the following area.
geolocator = Nominatim(user_agent="multiscale_meshgraph")
location = geolocator.geocode("Rome, Italy")
width, height = 10.0, 10.0
location_lat = location.latitude
location_lon = location.longitude if location.longitude >= 0 else location.longitude + 360.0
bounds = mesh_connectivity.Box(
  lat_min=location_lat - height / 2,
  lat_max=location_lat + height / 2,
  lon_min=location_lon - width / 2,
  lon_max=location_lon + width / 2,
)
location, bounds

# %%
if platform.node().endswith("leonardo.local"):
  data_dir = pathlib.Path("/leonardo_scratch/large/userexternal/scampane/xcast/data")
else:
  data_dir = pathlib.Path("../data")

# %%
dataset = xarray.open_dataset(
  data_dir / "dataset/dataset_tres-1d_res-0p25_levels-10_arco", engine="zarr"
)
dataset

# %% [markdown]
# ## Cartesian Grids

# %%
# TODO: IMPORTANT! CHECK GRID CONNECTIVITY FUNCTIONS!

# %%
mask = dataset["glorys_mask"].isel(level=0, drop=True)

grid_lat, grid_lon = np.meshgrid(mask["lat"], mask["lon"], indexing="ij")
masked_grid_lat = grid_lat[mask.astype(bool)]
masked_grid_lon = grid_lon[mask.astype(bool)]

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.set_extent([bounds.lon_min, bounds.lon_max, bounds.lat_min, bounds.lat_max])
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)
ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.4, color="k", linestyle="--")

ax.scatter(
  masked_grid_lon,
  masked_grid_lat,
  marker=".",
  color="green",
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

if save_figures:
  plt.savefig(output_dir / "grid_res-0.25_zoomin.png", bbox_inches="tight")

# %% [markdown]
# ## Hierarchical Triangle Mesh

# %%
coarse_mesh, coarse_boundary = ocean_mesh_utils.read_mesh(data_dir / "geometry/uniform_120km.msh")
coarse_mesh_within_box, coarse_within_box_mapping = mesh_connectivity.get_mesh_within_box(
  coarse_mesh, bounds
)
coarse_boundary_within_box = np.array(
  [coarse_within_box_mapping[n] for n in coarse_boundary if n in coarse_within_box_mapping]
)
coarse_mesh_graph_within_box = mesh_graph.mesh_to_latlon(coarse_mesh_within_box)

# %%
fine_mesh, fine_boundary = ocean_mesh_utils.read_mesh(data_dir / "geometry/uniform_25km.msh")
fine_mesh_within_box, fine_within_box_mapping = mesh_connectivity.get_mesh_within_box(
  fine_mesh, bounds
)
fine_boundary_within_box = np.array(
  [fine_within_box_mapping[n] for n in fine_boundary if n in fine_within_box_mapping]
)
fine_mesh_graph_within_box = mesh_graph.mesh_to_latlon(fine_mesh_within_box)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.axis("off")
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)

latitudes, longitudes = coarse_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="darkorange",
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

latitudes, longitudes = fine_mesh_graph_within_box.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="blue", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

if fine_boundary_within_box.size > 0:
  latitudes, longitudes = [
    fine_mesh_graph_within_box.vertices[i][fine_boundary_within_box] for i in [0, 1]
  ]
  ax.scatter(
    longitudes,
    latitudes,
    marker="X",
    color="blue",
    s=6.0,
    zorder=2,
    transform=ccrs.PlateCarree(),
  )

if save_figures:
  plt.savefig(output_dir / "latent_representation.png", bbox_inches="tight")

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.axis("off")
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)

# Add coarse mesh vertices
latitudes, longitudes = coarse_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="darkorange",
  s=1.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Add coarse mesh boundary vertices
if coarse_boundary_within_box.size > 0:
  latitudes, longitudes = [
    coarse_mesh_graph_within_box.vertices[i][coarse_boundary_within_box] for i in [0, 1]
  ]
  ax.scatter(
    longitudes,
    latitudes,
    marker="X",
    color="darkorange",
    s=6.0,
    zorder=2,
    transform=ccrs.PlateCarree(),
  )

# Add fine mesh vertices
latitudes, longitudes = fine_mesh_graph_within_box.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="blue", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

# Add coarse mesh edges
lc = plot_utils.get_line_collection(
  coarse_mesh_graph_within_box, linewidths=0.5, colors="darkorange", transform=ccrs.Geodetic()
)
ax.add_collection(lc)

if save_figures:
  plt.savefig(output_dir / "coarse_meshgraph.png", bbox_inches="tight")

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.axis("off")
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)

# Add coarse mesh vertices
latitudes, longitudes = coarse_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="darkorange",
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Add fine mesh vertices
latitudes, longitudes = fine_mesh_graph_within_box.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="blue", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

# Add fine mesh boundary vertices
if fine_boundary_within_box.size > 0:
  latitudes, longitudes = [
    fine_mesh_graph_within_box.vertices[i][fine_boundary_within_box] for i in [0, 1]
  ]
  ax.scatter(
    longitudes,
    latitudes,
    marker="X",
    color="blue",
    s=6.0,
    zorder=2,
    transform=ccrs.PlateCarree(),
  )

# Add fine mesh edges
lc = plot_utils.get_line_collection(
  fine_mesh_graph_within_box, linewidths=0.5, colors="blue", transform=ccrs.Geodetic()
)
ax.add_collection(lc)

if save_figures:
  plt.savefig(output_dir / "fine_meshgraph.png", bbox_inches="tight")

# %%
dummy_multiscale_typed_graph = mesh_connectivity.get_dummy_xscaling_graph(
  coarse_mesh_within_box, fine_mesh_within_box, name_a="coarse", name_b="fine"
)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.axis("off")
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)

# Add fine mesh vertices
latitudes, longitudes = fine_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="blue",
  alpha=0.6,
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Add fine mesh edges with alpha
lc = plot_utils.get_line_collection(
  fine_mesh_graph_within_box, linewidths=0.16, colors="blue", alpha=0.6, transform=ccrs.Geodetic()
)
ax.add_collection(lc)

# Add coarse mesh vertices
latitudes, longitudes = coarse_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="darkorange",
  alpha=0.6,
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Add downsampling ("fine2coarse") edges
downsampling_wgs_graph = mesh_graph.typed_to_latlon(
  dummy_multiscale_typed_graph, edge_set_name="fine_to_coarse"
)
lc = plot_utils.get_line_collection(
  downsampling_wgs_graph, linewidths=0.5, colors="red", transform=ccrs.Geodetic()
)
ax.add_collection(lc)

if save_figures:
  plt.savefig(output_dir / "downsample.png", bbox_inches="tight")

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.axis("off")
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="never")
)

# Add coarse mesh vertices
lc = plot_utils.get_line_collection(
  coarse_mesh_graph_within_box,
  linewidths=0.16,
  colors="darkorange",
  alpha=0.6,
  transform=ccrs.Geodetic(),
)
ax.add_collection(lc)

# Add coarse mesh edges with alpha
latitudes, longitudes = coarse_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="darkorange",
  alpha=0.6,
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Plot fine mesh vertices
latitudes, longitudes = fine_mesh_graph_within_box.vertices
ax.scatter(
  longitudes,
  latitudes,
  marker=".",
  color="blue",
  alpha=0.6,
  s=2.0,
  zorder=2,
  transform=ccrs.PlateCarree(),
)

# Add downsampling ("fine2coarse") edges
downsampling_wgs_graph = mesh_graph.typed_to_latlon(
  dummy_multiscale_typed_graph, edge_set_name="coarse_to_fine"
)
lc = plot_utils.get_line_collection(
  downsampling_wgs_graph, linewidths=0.5, colors="red", transform=ccrs.Geodetic()
)
ax.add_collection(lc)

if save_figures:
  plt.savefig(output_dir / "upsample.png", bbox_inches="tight")
