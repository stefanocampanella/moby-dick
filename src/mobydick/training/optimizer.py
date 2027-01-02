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
"""The optax optimizer and learning-rate schedule of the `[optimizer]` settings, from named transformations."""

import inspect
import logging
from collections.abc import Mapping

import haiku as hk
import optax

from mobydick.training.config import TrainingConfig

logger = logging.getLogger(__name__)


def get_weight_decay_mask(params: hk.Params) -> Mapping[str, Mapping[str, bool]]:
  """The parameters with weight decay: the weight matrices (`w` in Haiku), as in GraphCast. Not the biases, nor the scales
  and offsets of the layer normalizations, which would be pulled towards 0."""
  return hk.data_structures.map(lambda module, name, value: name == "w", params)


def get_gradient_norm_limit(configs: TrainingConfig) -> float:
  """The limit of the gradient's global norm in the optimizer's `clip_by_global_norm`, infinite without one."""
  for config in configs.optimizer.gradient_transformation:
    if config.name == "clip_by_global_norm":
      return float((config.model_extra or {})["max_norm"])
  return float("inf")


def get_optimizer(
  configs: TrainingConfig,
) -> tuple[optax.GradientTransformationExtraArgs, optax.Schedule]:
  logger.info(f"Optimizing with {configs.optimizer}")
  schedule_config = configs.optimizer.schedule
  try:
    scheduler_init = getattr(optax.schedules, schedule_config.name)
    scheduler = scheduler_init(**schedule_config.model_dump(exclude={"name"}, exclude_unset=True))
  except (AttributeError, TypeError, ValueError) as error:
    raise ValueError(f"optimizer.schedule ({schedule_config.name}): {error}") from error

  gradient_transformations = []
  for index, config in enumerate(configs.optimizer.gradient_transformation):
    try:
      gradient_transformation_init = getattr(optax, config.name)
      kwargs = config.model_dump(exclude={"name"}, exclude_unset=True)
      parameters = inspect.signature(gradient_transformation_init).parameters
      if "learning_rate" in parameters:
        kwargs["learning_rate"] = scheduler
      if any(name.startswith("weight_decay") for name in parameters):
        mask = next((name for name in ("weight_decay_mask", "mask") if name in parameters), None)
        if mask is not None:
          kwargs[mask] = get_weight_decay_mask
        elif "weight_decay" in kwargs:
          raise ValueError("its weight decay cannot be limited to the weight matrices")
      gradient_transformation = gradient_transformation_init(**kwargs)
    except (AttributeError, TypeError, ValueError) as error:
      raise ValueError(f"optimizer.gradient_transformation.{index} ({config.name}): {error}") from error
    gradient_transformations.append(gradient_transformation)
  optimizer = optax.chain(*gradient_transformations)

  return optimizer, scheduler
