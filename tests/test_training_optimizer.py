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
import pytest

from mobydick.training.config import NamedOptaxConfig
from mobydick.training.optimizer import get_gradient_norm_limit, get_optimizer


def _params() -> hk.Params:
  def network(x):
    return hk.LayerNorm(axis=-1, create_scale=True, create_offset=True)(hk.nets.MLP([4, 4])(x))

  params = hk.transform(network).init(jax.random.key(0), jnp.ones((2, 3)))
  return jax.tree.map(lambda p: p + 1.0, params)  # Biases and offsets start at 0, where decay does nothing.


def test_only_the_weight_matrices_decay(training_configs):
  """With no gradient, an update of the configured optimizer is the weight decay alone: only the weight matrices move,
  towards 0. Biases and the scales and offsets of layer normalizations stay: decay would pull the scales, which start at 1,
  to 0."""

  params = _params()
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


@pytest.mark.parametrize(
  "name, setting", [("lars", "weight_decay"), ("adabelief", "weight_decay"), ("adafactor", "weight_decay_rate")]
)
def test_other_optimizers_decay_the_weight_matrices_only(training_configs, name, setting):
  """Optax does not always call the mask of the weight decay `mask`: with these optimizers too, the decay changes the
  updates of the weight matrices and of nothing else."""
  params = _params()

  def second_update(**settings):
    training_configs.optimizer.gradient_transformation = [NamedOptaxConfig(name=name, **settings)]
    optimizer, _ = get_optimizer(training_configs)
    state = optimizer.init(params)
    for _ in range(2):  # The learning rate starts at 0.
      updates, state = optimizer.update(jax.tree.map(jnp.ones_like, params), state, params)
    return updates

  with_decay, without = second_update(**{setting: 0.5}), second_update()
  for (path, update), reference in zip(jax.tree.leaves_with_path(with_decay), jax.tree.leaves(without), strict=True):
    assert np.array_equal(update, reference) == (path[-1].key != "w"), path


def test_a_weight_decay_without_a_mask_is_refused(training_configs):
  """An optimizer whose decay would act on every parameter fails at the start, not silently."""
  training_configs.optimizer.gradient_transformation = [NamedOptaxConfig(name="novograd", weight_decay=0.1)]
  with pytest.raises(ValueError, match="novograd.*weight matrices"):
    get_optimizer(training_configs)


def test_the_gradient_norm_limit_is_that_of_the_clipping(training_configs):
  """Training warns when a gradient's norm is above this limit: it must be the norm from which the configured optimizer
  scales gradients down, and infinite (no warning) without clipping."""
  clip = NamedOptaxConfig(name="clip_by_global_norm", max_norm=2.0)
  training_configs.optimizer.gradient_transformation = [clip]
  optimizer, _ = get_optimizer(training_configs)
  limit = get_gradient_norm_limit(training_configs)
  for norm, expected in ((0.9 * limit, 0.9 * limit), (1.5 * limit, limit)):
    gradient = {"layer": {"w": jnp.array([norm])}}
    update, _ = optimizer.update(gradient, optimizer.init(gradient), gradient)
    np.testing.assert_allclose(jax.tree.leaves(update)[0], expected, rtol=1e-6)
  training_configs.optimizer.gradient_transformation = [NamedOptaxConfig(name="adamw")]
  assert get_gradient_norm_limit(training_configs) == float("inf")
