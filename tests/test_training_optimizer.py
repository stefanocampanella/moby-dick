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
"""Tests of the optimizer built from the `[optimizer]` settings: which parameters have weight decay."""

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from mobydick.training.optimizer import get_optimizer


def test_only_the_weight_matrices_decay(training_configs):
  """With no gradient, an update of the configured optimizer is the weight decay alone: only the weight matrices move,
  towards 0. Biases and the scales and offsets of layer normalizations stay: decay would pull the scales, which start at 1,
  to 0."""

  def network(x):
    return hk.LayerNorm(axis=-1, create_scale=True, create_offset=True)(hk.nets.MLP([4, 4])(x))

  params = hk.transform(network).init(jax.random.key(0), jnp.ones((2, 3)))
  params = jax.tree.map(lambda p: p + 1.0, params)  # Biases and offsets start at 0, where decay does nothing.
  optimizer, schedule = get_optimizer(training_configs)
  # The learning rate starts at 0: the second update is the first with one.
  state = optimizer.init(params)
  for _ in range(2):
    updates, state = optimizer.update(jax.tree.map(jnp.zeros_like, params), state, params)
  (decay,) = [t.weight_decay for t in training_configs.optimizer.gradient_transformation if hasattr(t, "weight_decay")]
  rate = float(np.asarray(schedule(1))) * decay
  assert rate > 0
  names = set()
  for (path, param), update in zip(jax.tree.leaves_with_path(params), jax.tree.leaves(updates), strict=True):
    name = path[-1].key
    names.add(name)
    np.testing.assert_allclose(update, -rate * param if name == "w" else np.zeros_like(param), rtol=1e-6)
  assert names == {"w", "b", "scale", "offset"}
