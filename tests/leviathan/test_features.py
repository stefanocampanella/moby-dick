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
"""Tests of the graph feature construction in model_utils."""

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mobydick.leviathan import features as model_utils

# From a node at (0°, 0°) to its neighbours one degree east, north, west and south, and their forward azimuths.
NEIGHBOURS_LON = np.array([0.0, 1.0, 0.0, -1.0, 0.0])
NEIGHBOURS_LAT = np.array([0.0, 0.0, 1.0, 0.0, -1.0])
SENDERS = np.zeros(4, dtype=int)
RECEIVERS = np.arange(1, 5)
AZIMUTHS_DEG = np.array([90.0, 0.0, -90.0, 180.0])

FEATURE_FLAGS = {
  "add_node_position": False,
  "add_node_coordinates": False,
  "add_edge_length": False,
  "add_edge_receiver_coordinates": False,
}


def _graph_edge_features(**flags) -> np.ndarray:
  _, edge_features = model_utils.get_graph_spatial_features(
    node_lon=NEIGHBOURS_LON,
    node_lat=NEIGHBOURS_LAT,
    senders=SENDERS,
    receivers=RECEIVERS,
    **{**FEATURE_FLAGS, **flags},
  )
  return edge_features


def _bipartite_edge_features(**flags) -> np.ndarray:
  # Longitudes in [0, 360) for the bipartite version.
  lon = np.mod(NEIGHBOURS_LON, 360.0)
  _, _, edge_features = model_utils.get_bipartite_graph_spatial_features(
    senders_node_lon=lon[:1],
    senders_node_lat=NEIGHBOURS_LAT[:1],
    senders=SENDERS,
    receivers_node_lon=lon,
    receivers_node_lat=NEIGHBOURS_LAT,
    receivers=RECEIVERS,
    **{**FEATURE_FLAGS, **flags},
  )
  return edge_features


@pytest.mark.parametrize("features", [_graph_edge_features, _bipartite_edge_features], ids=["graph", "bipartite"])
def test_edge_direction_is_the_unit_vector_east_and_north(features):
  """Edge direction features are (sin, cos) of the forward azimuth: (1, 0) eastwards, (0, 1) northwards, (-1, 0)
  westwards, (0, -1) southwards. They were computed from azimuths converted to degrees twice (pyproj returns
  degrees), i.e. sin and cos of meaningless angles."""
  edge_features = features(add_edge_fwd_azimuth=False, add_edge_direction=True)

  expected = np.stack([np.sin(np.deg2rad(AZIMUTHS_DEG)), np.cos(np.deg2rad(AZIMUTHS_DEG))], axis=-1)
  np.testing.assert_allclose(edge_features, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("features", [_graph_edge_features, _bipartite_edge_features], ids=["graph", "bipartite"])
def test_edge_forward_azimuth_is_in_turns(features):
  """The forward azimuth feature is in turns (a quarter eastwards, half southwards), as documented."""
  edge_features = features(add_edge_fwd_azimuth=True, add_edge_direction=False)

  np.testing.assert_allclose(edge_features[:, 0], AZIMUTHS_DEG / 360.0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("features", [_graph_edge_features, _bipartite_edge_features], ids=["graph", "bipartite"])
@pytest.mark.parametrize("normalization", [None, 50_000.0], ids=["longest_edge", "given_scale"])
def test_edge_length_is_divided_by_the_normalization_scale(features, normalization):
  """Edge lengths are divided by `edge_normalization`, a length (`model.mesh2grid_edge_normalization_factor` in the
  config is one number), or by the longest edge without it. The code unpacked it as a (location, scale) pair, so
  setting the option failed."""
  edge_features = features(
    add_edge_fwd_azimuth=False, add_edge_direction=False, add_edge_length=True, edge_normalization=normalization
  )

  # Geodesic lengths of one degree along the equator and along the meridian (WGS84).
  lengths = np.array([111_319.49, 110_574.39, 111_319.49, 110_574.39])
  expected = lengths / (lengths.max() if normalization is None else normalization)
  np.testing.assert_allclose(edge_features[:, 0], expected, rtol=1e-6)


def test_stacked_channels_are_one_per_level_and_time():
  """Each variable takes the product of the sizes of its dimensions other than batch, lat and lon (levels, times) as
  channels in the stacked layout; a variable with neither has one."""
  import xarray as xr

  dataset = xr.Dataset(
    {
      "surface": (("batch", "time", "lat", "lon"), np.zeros((2, 1, 3, 4))),
      "volume": (("batch", "time", "level", "lat", "lon"), np.zeros((2, 1, 5, 3, 4))),
      "static": (("lat", "lon"), np.zeros((3, 4))),
    }
  )
  assert model_utils.stacked_channels(dataset) == {"surface": 1, "volume": 5, "static": 1}
  stacked = model_utils.dataset_to_stacked(dataset.drop_vars("static"))
  assert stacked.sizes["channels"] == 6


def test_embedding_in_chunks_equals_embedding_at_once():
  """Embedding in chunks of 4 rows (the last one repeating rows of the one before) gives the parameters, values and gradients of the whole."""
  features = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)

  def embedder(chunk_size):
    options = {"mlp_hidden_dim": 8, "mlp_num_hidden_layers": 1, "output_dim": 5, "remat": True, "name": "embedder"}
    return hk.transform(lambda x: model_utils.Embedder(**options, chunk_size=chunk_size)(x))

  whole, chunked = embedder(0), embedder(4)
  params = whole.init(jax.random.key(0), features)
  assert jax.tree.map(np.shape, chunked.init(jax.random.key(0), features)) == jax.tree.map(np.shape, params)
  results = [
    jax.value_and_grad(lambda p, f=f: (f.apply(p, None, features) ** 2).sum())(params) for f in (whole, chunked)
  ]
  jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5), *results)
  np.testing.assert_allclose(chunked.apply(params, None, features), whole.apply(params, None, features), rtol=1e-5)


def test_positions_are_rounded_after_the_sine_and_cosine():
  """The features of a bfloat16 model are those of float32 to the rounding of the result. Coordinates rounded to bfloat16
  first gave errors of up to 0.026, and the same features to most neighbouring points of a 0.25 degree grid."""
  longitudes = np.arange(0, 360, 0.25, dtype=np.float32) / 360
  coordinates = np.stack([longitudes, np.full_like(longitudes, 0.25)], axis=-1)

  positions = model_utils.fixed_position_features(coordinates, jnp.bfloat16)

  assert positions.dtype == jnp.bfloat16
  angles = 2 * np.pi * coordinates.astype(np.float64)
  exact = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)
  np.testing.assert_allclose(np.asarray(positions, np.float32), exact, rtol=0, atol=2**-9 + 1e-6)
  assert len(np.unique(np.asarray(positions, np.float32), axis=0)) > 0.99 * len(longitudes)
