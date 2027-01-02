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
"""How a level of the model (the grid or a mesh) takes the result of the next, coarser one: the coarse-grid correction of
multigrid methods, in latent space.

A multigrid cycle moves a problem to a coarser level, changes the solution there, and adds the interpolated change, not
the coarse solution, to the finer one (the full approximation scheme: Brandt, 1977,
https://doi.org/10.1090/S0025-5718-1977-0431719-X). The message passing steps change the latent state of their nodes by
residual updates, so the same holds for latent states: a coarser level that changes nothing corrects nothing, and a finer
one keeps what the coarser cannot represent."""

from typing import NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from mobydick.gnn.layer_norm import Kernel, layer_norm
from mobydick.graphs.model_graphs import Bipartite


class Rows(NamedTuple):
  """The edges of a decoder by receiver: of each node that has them, the index, and its 3 senders with their weights. The
  receivers are in increasing order; those beyond the last node are padding."""

  receivers: jax.Array | np.ndarray  # [num_rows]
  senders: jax.Array | np.ndarray  # [num_rows, 3]
  weights: jax.Array | np.ndarray  # [num_rows, 3]


def decoder_rows(decoder: Bipartite) -> Rows:
  """The rows of a decoder, which has 0 or 3 edges for each node (checked by `ModelGraphs`)."""
  if decoder.weights is None:
    raise ValueError("Interpolation needs the weights of the decoder")
  order = np.argsort(decoder.receivers, kind="stable").reshape(-1, 3)
  return Rows(decoder.receivers[order[:, 0]], decoder.senders[order], decoder.weights[order].astype(np.float32))


def interpolate(decoder: Rows, values: jax.Array, num_receivers: int) -> jax.Array:
  """The values [num_senders, ...] of the coarser level's nodes at the finer level's [num_receivers, ...]: the mean of the
  3 vertices of the face that decodes each node, weighted by the barycentric weights of `decoder`; 0 at the nodes without
  decoder edges."""
  receivers, senders, weights = decoder
  weights = weights.reshape(-1, 3, *[1] * (values.ndim - 1))
  # The backward pass adds up the gradients of every node's receivers: in bfloat16 it would be less exact, and is much
  # slower on some GPUs.
  exact = values.astype(jnp.float32)
  # The three gathers one after the other: no array over all the edges.
  interpolated = sum(weights[:, corner] * exact[senders[:, corner]] for corner in range(3))
  result = jnp.zeros((num_receivers, *values.shape[1:]), values.dtype)
  return result.at[receivers].set(jnp.asarray(interpolated, values.dtype), unique_indices=True, indices_are_sorted=True)


def correct(
  fine: jax.Array, before: jax.Array, after: jax.Array, decoder: Rows, name: str, kernel: Kernel = "xla"
) -> jax.Array:
  """The latent state of the finer level's nodes [num_fine, batch, latent] plus the interpolated change of the coarser
  level's, from `before` to `after` its part of the cycle. A linear map (Haiku module `name`) takes the change from the
  latent space of one level to that of the other, and a layer normalization bounds it, as for every other update of a
  latent state: the change adds up over the steps, and without a bound it can grow until the activations of the next layer
  saturate and the training stops. Neither has a bias: no change, no correction. Nodes without decoder edges keep their
  state. `kernel` computes the normalization (`mobydick.gnn.layer_norm`)."""
  change = hk.Linear(fine.shape[-1], with_bias=False, name=name)(after - before)
  change = layer_norm(f"{name}_layer_norm", kernel, create_offset=False)(change)
  return fine + interpolate(decoder, change, fine.shape[0])
