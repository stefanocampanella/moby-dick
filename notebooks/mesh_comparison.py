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

# %%
# SPDX-FileCopyrightText: 2025 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
# TODO: add comments below Hierarchical Triangle Mesh section

# %% [markdown]
# # Global Ocean Mesh comparison
#
# In this notebook different meshes for the data-driven model under development are explored. The first is the icosahedral multi-mesh used by GraphCast as is, the second is a masked version of the previous, finally, a hierarchical triangle mesh obtained with `seamsh` has been considered.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import xarray as xr
from geopy.geocoders import Nominatim

from mobydick import (
  dataset_utils,
  graph_pruning,
  icosahedral_mesh,
  mesh_connectivity,
  mesh_graph,
  plot_utils,
)
from mobydick.leviathan import model

warnings.filterwarnings("ignore")

# %%
save_figures = True

output_dir = Path("outputs/mesh_comparison")
if not output_dir.exists():
  output_dir.mkdir(parents=True)

# %%
# The zoom-ins will be around the following area.
geolocator = Nominatim(user_agent="mesh_comparison")
location = geolocator.geocode("Rome")
width, height = 20.0, 10.0
bounds = (
  location.longitude - width / 2,
  location.longitude + width / 2,
  location.latitude - height / 2,
  location.latitude + height / 2,
)

# %%
dataset = xr.open_dataset("../data/dataset/dataset_tres-1d_res-0p25_levels-10_arco", engine="zarr")
dataset

# %% [markdown]
# ## Icosahedral Multi-Mesh

# %%
# Icosahedral hierarchical meshes are 3-dimensional and defined on a unit sphere.
# They will be projected on the reference geoid via PROJ, using `mesh_to_wgs`
SPLITS = 6

mesh_hierarchy = icosahedral_mesh.get_hierarchy_of_triangular_meshes_for_sphere(splits=SPLITS)


# %%
def hierarchy_to_nx(meshes):
  multimesh = mesh_graph.merge_meshes(meshes)
  wgs_graph = mesh_graph.mesh_to_latlon(multimesh, unit_sphere=True)
  nx_graph = mesh_graph.latlon_to_nx(wgs_graph)
  nx_graph.add_edges_from(zip(*multimesh.edges, strict=False))
  return nx_graph


# %%
mesh_graph.graph_summary(hierarchy_to_nx(mesh_hierarchy))

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.InterruptedGoodeHomolosine(emphasis="ocean"))
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="grey")
)

# Plot refinement levels separately, with thinner edges for finer meshes
for split, mesh in enumerate(mesh_hierarchy[:4]):
  wgs_graph = mesh_graph.mesh_to_latlon(mesh, unit_sphere=True)
  lc = plot_utils.get_line_collection(
    wgs_graph, linewidths=0.08 * (4 - split), colors="green", transform=ccrs.Geodetic()
  )
  ax.add_collection(lc)
  latitudes, longitudes = wgs_graph.vertices
  ax.scatter(
    longitudes,
    latitudes,
    marker=".",
    color="green",
    s=(4 - split),
    zorder=2,
    transform=ccrs.Geodetic(),
  )

# Add a rectangle patch around zoom-in
ax.add_patch(
  mpatches.Rectangle(
    xy=(location.longitude - width / 2, location.latitude - height / 2),
    width=width,
    height=height,
    facecolor="none",
    edgecolor="k",
    zorder=3,
    transform=ccrs.PlateCarree(),
  )
)
if save_figures:
  plt.savefig(output_dir / "icosahedral_multimesh.png", bbox_inches="tight")

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.set_extent(bounds)
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="black")
)
ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.4, color="k", linestyle="--")

# Plot refinement levels separately, with thinner edges for finer meshes
for split, mesh in enumerate(mesh_hierarchy):
  wgs_graph = mesh_graph.mesh_to_latlon(mesh, unit_sphere=True)
  lc = plot_utils.get_line_collection(
    wgs_graph, linewidths=0.08 * (7 - split), colors="green", transform=ccrs.Geodetic()
  )
  ax.add_collection(lc)
  latitudes, longitudes = wgs_graph.vertices
  ax.scatter(
    longitudes,
    latitudes,
    marker=".",
    color="green",
    s=(7 - split),
    zorder=2,
    transform=ccrs.Geodetic(),
  )

if save_figures:
  plt.savefig(output_dir / "icosahedral_multimesh_zoomin.png", bbox_inches="tight")

# %%
mask = dataset[["glorys_mask"]].isel(level=0, drop=True)
mask = dataset_utils.Process().regrid(
  mask,
  method="conservative",
  latitude_dim="lat",
  longitude_dim="lon",
  kwargs={"skipna": True},
  grid={
    "south": -90.0,
    "north": 90.0,
    "west": 0.0,
    "east": 359.5,
    "resolution_lat": 0.5,
    "resolution_lon": 0.5,
  },
)
mask = mask["glorys_mask"]
mask = mask.astype(bool)
mask

# %%
# Multi-mesh masking is per refinement level, as it depends on `_get_max_edge_distance(mesh)`,
# here we select only the first 4 levels and se `RADIUS_QUERY_FRACTION_EDGE_LENGTH` accordingly.
RADIUS_QUERY_FRACTION_EDGE_LENGTH = 0.2

coarse_multimesh = mesh_graph.merge_meshes(mesh_hierarchy[:4])
connected_mesh_nodes = graph_pruning.get_connected_mesh_nodes(
  grid_lat=mask["lat"].to_numpy(),
  grid_lon=mask["lon"].to_numpy(),
  mesh_graph=coarse_multimesh,
  mask=mask.to_numpy(),
  query_radius=model._get_max_edge_distance(coarse_multimesh) * RADIUS_QUERY_FRACTION_EDGE_LENGTH,
  workers=-1,
)
masked_coarse_multimesh, _ = graph_pruning.prune_mesh(
  marked_vertices=connected_mesh_nodes, mesh=coarse_multimesh
)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.InterruptedGoodeHomolosine(emphasis="ocean"))
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="black")
)

# Masking operates on `MultiMeshGraph`, which is *not* a hierarchical mesh, as it stores faces only for the finest mesh.
# As for GraphCast, this piece of information is enough, because faces are used only in the decoder, which requires only the latter.
masked_coarse_wgs_graph = mesh_graph.mesh_to_latlon(masked_coarse_multimesh, unit_sphere=True)
lc = plot_utils.get_line_collection(
  masked_coarse_wgs_graph, linewidths=0.16, colors="green", transform=ccrs.Geodetic()
)
ax.add_collection(lc)
latitudes, longitudes = masked_coarse_wgs_graph.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="green", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

if save_figures:
  plt.savefig(output_dir / "masked_icosahedral_multimesh.png", bbox_inches="tight")

# %%
# Adjust `RADIUS_QUERY_FRACTION_EDGE_LENGTH` to work with 6 levels of refinement,
# i.e. the multi-mesh used in GraphCast paper.
RADIUS_QUERY_FRACTION_EDGE_LENGTH = 0.6

fine_multimesh = mesh_graph.merge_meshes(mesh_hierarchy)
connected_mesh_nodes = mesh_connectivity.get_connected_mesh_nodes(
  grid_lat=mask.lat,
  grid_lon=mask.lon,
  mesh_graph=fine_multimesh,
  mask=mask,
  query_radius=model._get_max_edge_distance(fine_multimesh) * RADIUS_QUERY_FRACTION_EDGE_LENGTH,
  workers=-1,
)
masked_fine_multimesh, _ = mesh_connectivity.prune_mesh(
  marked_vertices=connected_mesh_nodes, mesh=fine_multimesh
)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.set_extent(bounds)
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="black")
)
ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.4, color="k", linestyle="--")

masked_fine_wgs_graph = mesh_graph.mesh_to_latlon(masked_fine_multimesh, unit_sphere=True)
lc = plot_utils.get_line_collection(
  masked_fine_wgs_graph, linewidths=0.16, colors="green", transform=ccrs.Geodetic()
)
ax.add_collection(lc)
latitudes, longitudes = masked_fine_wgs_graph.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="green", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

if save_figures:
  plt.savefig(output_dir / "masked_icosahedral_multimesh_zoomin.png", bbox_inches="tight")

# %% [markdown]
# ## Hierarchical Triangle Mesh

# %%
coarse_ocean_mesh, _ = ocean_mesh_utils.read_mesh("../data/geometry/constant_size_coarse.msh")
coarse_ocean_mesh_graph = mesh_graph.mesh_to_latlon(coarse_ocean_mesh)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.InterruptedGoodeHomolosine(emphasis="ocean"))
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="grey")
)
latitudes, longitudes = coarse_ocean_mesh_graph.vertices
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
lc = plot_utils.get_line_collection(
  coarse_ocean_mesh_graph, linewidths=0.16, colors="green", transform=ccrs.Geodetic()
)
ax.add_collection(lc)
ax.add_patch(
  mpatches.Rectangle(
    xy=(location.longitude - width / 2, location.latitude - height / 2),
    width=width,
    height=height,
    facecolor="none",
    edgecolor="k",
    zorder=3,
    transform=ccrs.PlateCarree(),
  )
)
if save_figures:
  plt.savefig(output_dir / "coarse_ocean_mesh.png", bbox_inches="tight")

# %%
fine_ocean_mesh, _ = ocean_mesh_utils.read_mesh("../data/geometry/constant_size_fine.msh")
fine_ocean_mesh_zoomin, _ = mesh_connectivity.get_mesh_within_box(fine_ocean_mesh, bounds)
fine_ocean_mesh_graph_zoomin = mesh_graph.mesh_to_latlon(fine_ocean_mesh_zoomin)

# %%
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator())
ax.add_feature(
  cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="black")
)
ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.4, color="k", linestyle="--")
lc = plot_utils.get_line_collection(
  fine_ocean_mesh_graph_zoomin, linewidths=0.16, colors="green", transform=ccrs.Geodetic()
)
ax.add_collection(lc)
latitudes, longitudes = fine_ocean_mesh_graph_zoomin.vertices
ax.scatter(
  longitudes, latitudes, marker=".", color="green", s=2.0, zorder=2, transform=ccrs.PlateCarree()
)

if save_figures:
  plt.savefig(output_dir / "fine_ocean_mesh_zoomin.png", bbox_inches="tight")
