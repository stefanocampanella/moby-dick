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
"""The predictor training builds (the model of `[model] architecture` in its wrappers), its graphs and its initial
parameters."""

import functools
import logging
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

import haiku as hk
import jax
import xarray as xr
from jax import checkpoint_policies as cp

from mobydick.data.source import InputsTargetsForcings
from mobydick.gnn.deep_typed_graph_net import STEP_INPUT
from mobydick.gnn.layer_norm import available_kernel
from mobydick.graphs.graph_store import read_graph_store
from mobydick.graphs.model_graphs import ModelGraphs
from mobydick.graphs.partition import Part, partition
from mobydick.models import MODELS
from mobydick.predictors.base import Predictor
from mobydick.predictors.casting import Bfloat16Cast
from mobydick.predictors.mask import Mask
from mobydick.predictors.normalization import InputNormalization, OutputNormalization
from mobydick.task import Task
from mobydick.training.config import PolicyConfig, TrainingConfig
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)

Datasets = tuple[xr.Dataset, ...]
MaybeDatasets = tuple[Datasets | None, ...]
DatasetsOrDataArrays = tuple[xr.Dataset | xr.DataArray, ...]
Paths = tuple[pathlib.Path, ...]
Params = hk.Params | hk.MutableParams | dict[str, Any]
JAXLossAndDiagnostics = tuple[jax.Array, Mapping[str, jax.Array]]


def get_graphs(configs: TrainingConfig) -> ModelGraphs:
  """The grid, meshes and graphs of the model, from the graph store of `[graph] path`."""
  logger.info(f"Reading the graphs from {configs.graph.path}")
  return read_graph_store(configs.graph.path)


def get_policy(settings: PolicyConfig) -> Callable | None:
  """What rematerialized blocks keep for the backward pass besides their inputs: nothing, or, with
  `offload_step_inputs`, the inputs of the message passing steps, on the host. With `compress_step_inputs` the copies in 8
  bits have the name instead, and are kept in either case."""
  if not settings.offload_step_inputs:
    return cp.save_only_these_names(STEP_INPUT) if settings.compress_step_inputs else None
  return cp.save_and_offload_only_these_names(
    names_which_can_be_saved=[],
    names_which_can_be_offloaded=[STEP_INPUT],
    offload_src="device",
    offload_dst="pinned_host",
  )


@functools.lru_cache(maxsize=1)  # The predictor is built at every trace, always on the same graphs.
def _partition(graphs: ModelGraphs, cycle_steps: tuple[int, ...], num_parts: int) -> tuple[Part, ...]:
  return tuple(partition(graphs, cycle_steps, num_parts))


def get_parts(graphs: ModelGraphs, cycle_steps: tuple[int, ...], num_parts: int) -> tuple[Part, ...]:
  """The parts of the graphs for `policy.gradient_parts` or `policy.devices_per_window`; none for 1: the whole graphs."""
  return _partition(graphs, cycle_steps, num_parts) if num_parts > 1 else ()


def get_predictor(
  configs: TrainingConfig,
  task: Task,
  graphs: ModelGraphs,
  mean_by_level: xr.Dataset | None,
  stddev_by_level: xr.Dataset | None,
  loss_masks: xr.Dataset,
  diffs_stddev_by_level: xr.Dataset | None = None,
  sea_area: xr.Dataset | None = None,
  sea_masks: xr.Dataset | None = None,
  device_groups: bool = False,
) -> Predictor:
  """The model of `[model] architecture` for `task` (with resolved levels), wrapped, outermost first: Mask
  (per-variable loss masks, points weighted by sea_area) -> OutputNormalization (residuals divided by diffs_stddev_by_level) -> InputNormalization
  (0 outside sea_masks; only with mean_by_level or stddev_by_level) -> Bfloat16Cast (with `policy.bfloat16`).

  With device_groups the devices share windows as `policy.devices_per_window` says: the predictor is then for `shard_map`
  over a mesh of `parallel.make_device_mesh`. Without, it runs whole on each device."""
  # Deeper one-step predictor, the model of `[model] architecture`.
  predictor = MODELS[configs.model.architecture](
    _settings=configs.model,
    _task=task,
    _graphs=graphs,
    _scan=configs.policy.scan,
    _compress_step_inputs=configs.policy.compress_step_inputs,
    _remat=True,
    _policy=get_policy(configs.policy),
    _prevent_cse=configs.policy.prevent_cse,
    _edge_chunk_size=configs.policy.edge_chunk_size,
    _layer_norm_kernel=available_kernel(configs.policy.layer_norm_kernel),
    _gradient_parts=get_parts(graphs, configs.model.cycle_steps, configs.policy.gradient_parts),
    _device_parts=get_parts(graphs, configs.model.cycle_steps, configs.policy.devices_per_window)
    if device_groups
    else (),
  )

  # Modify inputs/outputs of the model to handle conversion to from/to float32 to/from BFloat16.
  predictor = Bfloat16Cast(predictor, enabled=configs.policy.bfloat16)

  # Normalization wraps `casting.Bfloat16Cast`, so the casting to/from BFloat16 happens on normalized values.
  if mean_by_level is not None or stddev_by_level is not None:
    predictor = InputNormalization(
      predictor,
      scales=stddev_by_level,
      locations=mean_by_level,
      skip_names=configs.normalization.skip_names,
      sea_masks=sea_masks,
      difference_scales=diffs_stddev_by_level if configs.normalization.input_differences else None,
    )
  predictor = OutputNormalization(
    predictor, residual_scales=diffs_stddev_by_level, scales=stddev_by_level, locations=mean_by_level
  )

  # Mask inputs/outputs. Notice, other not finite values (i.e., inf) are not filled with mask.fill_value.
  predictor = Mask(predictor, mask=loss_masks, value=configs.mask.fill_value, area=sea_area)

  return predictor


def get_params(
  init_fn: Callable[..., Params],
  sample: InputsTargetsForcings,
  configs: TrainingConfig,
  seed: int | None = None,
) -> Params:
  """Initialize the parameters from a sample (mobydick.data.pipeline.get_init_sample): only its shapes matter."""
  seed = configs.seed if seed is None else seed
  rng_key = jax.random.key(seed)
  logger.info(f"Initializing parameters with {seed=}")
  return init_fn(rng_key, xarray_jax.device_put(sample))
