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
# # Mesh sanity checks
#
# When designing a triangular mesh of the ocean to be used as a latent processor graph in encode-process-decode architecture, one encounters the same problems that emerge when incorporating simulation data coming from different Earth system components developed indipendently. Indeed, each simulation setting might define differently the geometry of the domain (e.g. use different approximations for the geoid, or use different definitions for the coastlines). However, even when the domain is exactly the same, the use of different discretizations introduce inconsistencies and aliasing. Fortunately, the encoder and decoder of the proposed architecture are flexible enough that such issues do not constitute a severe threat. Some care is required though. 
#
# Firstly, notice that if the ball with prescribed radius around a mesh node does not contain at least one valid grid point, then the features of such mesh node will not be updated during the encode phase. Secondly, if a mesh node does not belong to at least one triangle which is the nearest (among those of the whole mesh) to some grid point, then its features value will not be used in message passing steps on the decode graph. However, in both previous cases, such mesh nodes will participate in message passing on the processor graph.
#
# As the internals of deep neural networks are not fully understood, and it is unknown, a-priori, what could be the effect of including in the latent processor graph such "_disconnected_" nodes, which have no analogue in GraphCast, we chose the most conservative option: to eliminate them. Furthermore, as it is convenient to continue working with a processor graph which is also a mesh, we need to filter faces along with vertices and edges. 
#
# Indeed, the implementation of `mask_mesh` translates the problem of filtering invalid vertices, to that of filtering invalid faces (a face is valid if one, or all, depending on the selected mode, of its vertices are valid), and then removing vertices that do not belong to any marked face.
#
# As illustrated in this notebook. All of the removed points were close to Antarctica, due to differences in the coastlines definitions between the NaturalEarth and GLORYS12, and due to the fact that GLORYS12 mask all points below 90°S.

# %%
# SPDX-FileCopyrightText: 2025 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import pathlib
import platform

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from mobydick.geospatial_mesh_utils import (
  get_transform,
  read_mesh,
)
from mobydick.graph_pruning import get_connected_mesh_nodes, prune_mesh
from mobydick.mesh_graph import MeshGraph, faces_to_edges, mesh_to_latlon
from mobydick.plot_utils import get_line_collection

# %%
if platform.node().endswith("leonardo.local"):
  data_dir = pathlib.Path("/leonardo_scratch/large/userexternal/scampane/xcast/data")
else:
  data_dir = pathlib.Path("../data")

# %%
dataset = xr.open_dataset(
  data_dir / "dataset/dataset_tres-1d_res-0p25_levels-10_arco", engine="zarr"
)
dataset = dataset.isel(time=slice(0, 8))
dataset

# %%
ocean_mesh, boundary_nodes = read_mesh(data_dir / "geometry/uniform_120km.msh")
ocean_mesh_graph = MeshGraph(
  vertices=ocean_mesh.vertices, edges=faces_to_edges(ocean_mesh.faces), faces=ocean_mesh.faces
)
ocean_mesh_graph


# %%
def get_max_edge_distance(mesh):
  senders, receivers = faces_to_edges(mesh.faces)
  edge_distances = np.linalg.norm(mesh.vertices[senders] - mesh.vertices[receivers], axis=-1)
  return edge_distances.max()


query_radius = 0.6 * get_max_edge_distance(ocean_mesh_graph)
query_radius

# %%
mask = dataset["glorys_mask"].isel(level=0, drop=True)

connected_mesh_nodes = get_connected_mesh_nodes(
  grid_lat=mask["lat"],
  grid_lon=mask["lon"],
  mesh_graph=ocean_mesh_graph,
  mask=mask,
  query_radius=0.6 * get_max_edge_distance(ocean_mesh_graph),
  workers=-1,
)

connected_mesh_graph, _ = prune_mesh(connected_mesh_nodes, ocean_mesh_graph, mode="all")
connected_mesh_graph


# %%
def get_node_set(graph):
  return set(tuple(graph.vertices[n, :].tolist()) for n in range(graph.vertices.shape[0]))


# %%
all_nodes = get_node_set(ocean_mesh_graph)
connected_nodes = get_node_set(connected_mesh_graph)
removed_nodes = np.stack(list(all_nodes - connected_nodes))

# %%
removed_nodes_coords = get_transform(cartesian_proj, platecarree_proj)(removed_nodes)[:, 0:2]
removed_nodes_df = pd.DataFrame(
  dict(longitude=removed_nodes_coords[:, 0], latitude=removed_nodes_coords[:, 1])
)
removed_nodes_df

# %%
removed_nodes_df.hvplot.points("longitude", "latitude", geo=True, tiles=True, height=300, width=700)


# %%
def plot_orthographic(**kwargs):
  fig = plt.figure()

  ax = fig.add_subplot(1, 1, 1, projection=ccrs.Orthographic(**kwargs))

  ax.add_feature(
    cfeature.NaturalEarthFeature("physical", "land", "50m", edgecolor="face", facecolor="grey")
  )

  connected_mesh_wgs_graph = mesh_to_latlon(connected_mesh_graph)

  latitudes, longitudes = connected_mesh_wgs_graph.vertices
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

  lc = get_line_collection(
    connected_mesh_wgs_graph, linewidths=0.16, colors="green", transform=ccrs.Geodetic()
  )
  ax.add_collection(lc)


# %%
plot_orthographic(central_latitude=-90)

# %%
plot_orthographic(central_latitude=90)
