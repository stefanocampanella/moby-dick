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
import json
import logging
import math
import pathlib
import typing
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np
import orbax.checkpoint as ocp
import orbax.checkpoint.logging
from grain.checkpoint import CheckpointRestore as IterDatasetRestore
from grain.checkpoint import CheckpointSave as IterDatasetSave
from jax.experimental import multihost_utils
from orbax.checkpoint.args import PyTreeRestore, PyTreeSave

from mobydick.data.grain_runtime import GRAIN_ENV_PREFIX
from mobydick.data.pipeline import (
  DatasetStream,
  InputsTargetsForcingsIterator,
)
from mobydick.training.config import CheckpointConfig, TrainingConfig
from mobydick.training.predictor import Params

logger = logging.getLogger(__name__)


class OrbaxLogger(orbax.checkpoint.logging.AbstractLogger):
  def __init__(self):
    self._logger = logging.getLogger(orbax.checkpoint.__name__)

  def log_entry(self, msg, *args, **kwargs):
    self._logger.info(msg, *args, **kwargs)


# Checkpoint metric used to rank checkpoints (lower is better).
# Metrics of a checkpoint (CheckpointConfig.best_metric).
VALID_LOSS = "valid_loss"
ROLLOUT_LOSS = "rollout_loss"


def get_checkpoint_manager(
  ckpt_path: pathlib.Path,
  checkpoints: CheckpointConfig,
  scored: bool,
) -> ocp.CheckpointManager:
  """A manager that keeps the latest checkpoints, and if scored (by validation) also the best by
  checkpoints.best_metric.

  The training loop decides when to save (save_checkpoint saves unconditionally). Checkpoints without
  metrics (preemption saves) are kept only while they are among the latest.
  """
  logger.info(f"Reading from and saving checkpoints to {ckpt_path}")

  def best_metric(metrics: Mapping[str, float]) -> float:
    # Last: checkpoints without this metric (saved with another best_metric, before --continue), and those whose rollouts
    # diverged, as comparisons with NaN would leave the checkpoints unsorted.
    value = metrics.get(checkpoints.best_metric, math.inf)
    return math.inf if math.isnan(value) else value

  policies: list[ocp.checkpoint_managers.PreservationPolicy] = [
    ocp.checkpoint_managers.LatestN(n=checkpoints.keep_latest)
  ]
  if scored and checkpoints.keep_best > 0:
    # BestN keeps the last n checkpoints in sorted order: sort in descending order to keep the lowest losses.
    policies.append(
      ocp.checkpoint_managers.BestN(
        get_metric_fn=best_metric, reverse=True, n=checkpoints.keep_best, keep_checkpoints_without_metrics=False
      )
    )
  ckpt_mngr_options = ocp.CheckpointManagerOptions(
    preservation_policy=ocp.checkpoint_managers.AnyPreservationPolicy(policies),
    # best_fn only ranks checkpoints for best_step(); retention is the preservation policy's.
    best_fn=best_metric if scored else None,
    best_mode="min",
    enable_async_checkpointing=checkpoints.enable_async_checkpointing,
  )
  return ocp.CheckpointManager(ckpt_path, options=ckpt_mngr_options, logger=OrbaxLogger())


SETTINGS_FILE = "settings.json"


def _differences(old: typing.Any, new: typing.Any, key: str = "") -> list[str]:
  """The settings that differ between two trees of dictionaries, as `key: old -> new`."""
  if isinstance(old, dict) and isinstance(new, dict):
    names = [*old, *(name for name in new if name not in old)]
    return [line for name in names for line in _differences(old.get(name), new.get(name), f"{key}.{name}".strip("."))]
  return [] if old == new else [f"{key}: {old!r} -> {new!r}"]


def record_settings(ckpt_path: pathlib.Path, configs: TrainingConfig) -> None:
  """Write the settings, `--set` ones included, beside the checkpoints, and warn of those that changed since the run
  being continued: one started with `--set` has to be continued with the same options."""
  if jax.process_index() != 0:
    return
  path = ckpt_path / SETTINGS_FILE
  settings = configs.model_dump(mode="json")
  if path.exists():
    for difference in _differences(json.loads(path.read_text()), settings):
      logger.warning(f"Continuing with other settings than the run before: {difference}")
  path.write_text(json.dumps(settings, indent=2) + "\n")


GRAIN_NUM_WORKERS_ITEM = "grain_num_workers"
# Grain num_workers of each iterator item, one value per JAX process.
GrainNumWorkers = Mapping[str, list[int]]


def gather_grain_num_workers(train_stream: DatasetStream) -> GrainNumWorkers:
  """Gather the Grain num_workers of the training stream from all processes, which may autotune it independently."""
  local = np.array([train_stream.options.num_workers])
  gathered = multihost_utils.process_allgather(local) if jax.process_count() > 1 else local[None]
  return {"train_iterator": gathered[:, 0].tolist()}


def check_grain_num_workers(
  ckpt_mngr: ocp.CheckpointManager,
  step: int,
  grain_num_workers: GrainNumWorkers,
  items: typing.Iterable[str],
) -> None:
  """Raise if the given iterator items of a checkpoint were saved with a different Grain num_workers."""
  # Checkpoints saved before Grain num_workers was recorded have no such item.
  if not (ckpt_mngr.directory / str(step) / GRAIN_NUM_WORKERS_ITEM).exists():
    logger.warning(f"Checkpoint {step=} does not record Grain num_workers; cannot check it matches the current run.")
    return
  saved = ckpt_mngr.restore(step, args=ocp.args.Composite(**{GRAIN_NUM_WORKERS_ITEM: ocp.args.JsonRestore()}))
  saved = saved[GRAIN_NUM_WORKERS_ITEM]
  for item in items:
    if saved.get(item) != grain_num_workers[item]:
      raise ValueError(
        f"Checkpoint {step=} was saved with Grain num_workers={saved.get(item)} for {item} (one value per process), "
        f"but the current run uses {grain_num_workers[item]}. Grain's iterator state depends on num_workers: set "
        f"{GRAIN_ENV_PREFIX}NUM_WORKERS to the saved value (and disable "
        "grain_dataset.pick_performance_config) to restore this checkpoint."
      )


def save_checkpoint(
  ckpt_mngr: ocp.CheckpointManager,
  step: int,
  train_iterator: InputsTargetsForcingsIterator,
  params: Params,
  opt_state: Params,
  grain_num_workers: GrainNumWorkers,
  metrics: Mapping[str, float] | None = None,
) -> None:
  """Save a checkpoint of the state after the given step; the caller decides when. Metrics are host values."""
  ckpt_mngr.save(
    step,
    args=ocp.args.Composite(
      train_iterator=IterDatasetSave(train_iterator),
      params=PyTreeSave(params),
      opt_state=PyTreeSave(opt_state),
      **{GRAIN_NUM_WORKERS_ITEM: ocp.args.JsonSave(dict(grain_num_workers))},
    ),
    metrics=None if metrics is None else dict(metrics),
    # Bypass Orbax's own save decision (should_save): the loop decides.
    force=True,
  )


def restore_checkpoint(
  ckpt_mngr: ocp.CheckpointManager,
  step: int,
  train_iterator: InputsTargetsForcingsIterator | None = None,
  params: Params | None = None,
  opt_state: Params | None = None,
  grain_num_workers: GrainNumWorkers | None = None,
) -> Mapping[str, Any]:
  """Restore the given items; the iterator requires grain_num_workers, which must match the saved value.

  Checkpoints saved with a test_iterator item (before the test loss was dropped) restore too: it is not read.
  """
  logger.info(f"Restoring {step=}")
  if train_iterator is not None:
    if grain_num_workers is None:
      raise ValueError("grain_num_workers is required to restore the dataset iterator.")
    check_grain_num_workers(ckpt_mngr, step, grain_num_workers, ["train_iterator"])
  composite_args = {}
  if train_iterator is not None:
    composite_args["train_iterator"] = IterDatasetRestore(train_iterator)
  if params is not None:
    composite_args["params"] = PyTreeRestore(params)
  if opt_state is not None:
    composite_args["opt_state"] = PyTreeRestore(opt_state)
  if not composite_args:
    raise ValueError("No restore arguments specified.")
  return ckpt_mngr.restore(step=step, args=ocp.args.Composite(**composite_args))
