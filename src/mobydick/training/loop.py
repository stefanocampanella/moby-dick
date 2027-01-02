# SPDX-FileCopyrightText: 2025 Stefano Campanella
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
import atexit
import logging
import os
import pathlib
import shutil
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import grain.python as grain
import haiku as hk
import jax
import numpy as np
import optax
import xarray as xr
from jax.experimental.multihost_utils import sync_global_devices
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from mobydick.data import pipeline
from mobydick.data.grain_runtime import GrainRuntimeConfig
from mobydick.predictors import autoregressive
from mobydick.training import checkpoints, memory
from mobydick.training.config import TrainingConfig
from mobydick.training.inputs import read_inputs
from mobydick.training.optimizer import get_gradient_norm_limit, get_optimizer
from mobydick.training.parallel import data_parallel, make_device_mesh, next_batch_on_device
from mobydick.training.predictor import (
  Datasets,
  DatasetsOrDataArrays,
  JAXLossAndDiagnostics,
  Params,
  get_params,
  get_predictor,
)
from mobydick.training.saved_model import is_saved_model, save_model
from mobydick.training.tensorboard import TensorboardLogger
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)

# Exit status of a run stopped after a preemption checkpoint (EX_TEMPFAIL): resume it with --continue.
PREEMPTED_EXIT_STATUS = 75


class Preempted(Exception):
  """Training stopped after saving the checkpoint of a preemption step: resume it with --continue."""

  def __init__(self, step: int):
    super().__init__(f"preempted after step {step}")
    self.step = step


def first_step(restored_step: int | None) -> int:
  """The first step to run: a checkpoint holds the state after its step, so a restored run continues after it."""
  return 0 if restored_step is None else restored_step + 1


def check_writable_paths(
  output_path: pathlib.Path,
  checkpoint_dir: pathlib.Path,
  tensorboard_dir: pathlib.Path | None,
  start_fresh: bool = False,
  overwrite: bool = False,
) -> None:
  """Check that the model directory, the checkpoint directory and the TensorBoard directory can be written.

  Creates missing directories, and empties the checkpoint directory if start_fresh.
  """
  # Saving the model with overwrite deletes output_path and everything in it.
  for directory in (checkpoint_dir, tensorboard_dir):
    if directory is not None and output_path.resolve() in (directory.resolve(), *directory.resolve().parents):
      raise ValueError(f"The model directory {output_path} must not be or contain {directory}.")

  def ensure_directory_exists(directory: pathlib.Path):
    if jax.process_index() == 0 and not directory.exists():
      directory.mkdir(parents=True, exist_ok=True)
    sync_global_devices(f"ensure_{directory}_exists")

  def empty_directory(directory: pathlib.Path):
    logger.info(f"Emptying {directory}")
    if jax.process_index() == 0:
      if directory.exists():
        shutil.rmtree(directory)
      directory.mkdir(parents=True, exist_ok=True)
    sync_global_devices(f"empty_{directory}")

  # The final model is written to the directory output_path, whose parent directory is created if missing. Without
  # overwrite, output_path must not exist; with overwrite, an existing one must be a saved model. save_model writes the
  # new one in a temporary directory beside it, renames the old one aside and the new one into place (the parent must
  # be writable), then deletes the old one (every directory in it must be writable).
  ensure_directory_exists(output_path.parent)
  if output_path.exists():
    if not overwrite:
      raise FileExistsError(f"{output_path} already exists.")
    if not is_saved_model(output_path):
      raise FileExistsError(f"{output_path} exists and is not a saved model: it is not replaced.")
    for directory in (output_path, *(path for path in output_path.rglob("*") if path.is_dir())):
      if not os.access(directory, os.W_OK | os.X_OK):
        raise PermissionError(f"{directory} is not writable: the saved model {output_path} cannot be replaced.")
  if not os.access(output_path.parent, os.W_OK | os.X_OK):
    raise PermissionError(f"{output_path.parent} is not writable.")

  # Checkpoints are saved to and restored from checkpoint_dir, which must be readable and writable.
  ensure_directory_exists(checkpoint_dir)
  if start_fresh and any(checkpoint_dir.iterdir()):
    empty_directory(checkpoint_dir)
  if not os.access(checkpoint_dir, os.R_OK | os.W_OK):
    raise PermissionError(f"{checkpoint_dir} is not readable and/or writable.")

  # TensorBoard logs go to tensorboard_dir, which must be writable.
  if tensorboard_dir is not None:
    ensure_directory_exists(tensorboard_dir)
    if not os.access(tensorboard_dir, os.W_OK):
      raise PermissionError(f"{tensorboard_dir} is not writable.")


@atexit.register
def _shutdown_jax_distributed():
  jax.distributed.shutdown()


def run(
  configs: TrainingConfig,
  output_path: pathlib.Path,
  train_path: pathlib.Path,
  grain_runtime: GrainRuntimeConfig,
  *,
  restart_from_previous_checkpoint: bool = False,
  overwrite: bool = False,
  tensorboard_logdir: pathlib.Path | None = None,
  start_time: float | None = None,
) -> None:
  """Train the model of `configs`, with checkpoints in train_path, and save the final model to output_path.

  Continues from the latest checkpoint with restart_from_previous_checkpoint, otherwise empties train_path. Raises
  Preempted after saving a checkpoint at a preemption. start_time (time.perf_counter) starts the elapsed time of the
  step lines, by default now.
  """
  start_time = time.perf_counter() if start_time is None else start_time
  jax.distributed.initialize()
  logger.info(
    f"Using a JAX mesh with {jax.device_count()} devices "
    f"({'multi-host setup' if jax.process_count() > 1 else 'single-host setup'})."
  )

  check_writable_paths(
    output_path,
    train_path,
    tensorboard_logdir,
    start_fresh=not restart_from_previous_checkpoint,
    overwrite=overwrite,
  )
  checkpoints.record_settings(train_path, configs)

  graphs, dataset, task, scales, loss_masks, sea_area, sea_masks = read_inputs(configs)
  static_data = xarray_jax.wrap_data((*scales, loss_masks, sea_area, sea_masks), to_jax=True, np_contiguous=False)

  def make_predictor(static_data: tuple[xr.Dataset, ...]) -> autoregressive.Predictor:
    mean, std, residual_scales, loss_masks, sea_area, sea_masks = static_data
    predictor = get_predictor(
      configs=configs,
      task=task,
      graphs=graphs,
      mean_by_level=mean,
      stddev_by_level=std,
      loss_masks=loss_masks,
      diffs_stddev_by_level=residual_scales,
      sea_area=sea_area,
      sea_masks=sea_masks,
      device_groups=True,
    )
    # As many steps as the targets have. In the backward pass each step is computed again from its inputs, so the memory
    # of the device hardly depends on their number.
    return autoregressive.Predictor(predictor, gradient_checkpointing=True)

  @hk.transform
  def loss_fn(data: Datasets, static_data: tuple[xr.Dataset, ...]) -> JAXLossAndDiagnostics:
    inputs, targets, forcings = data
    loss, diagnostics = make_predictor(static_data).loss(inputs=inputs, targets=targets, forcings=forcings)
    assert loss.dims == ("batch",) and all(scalar.dims == ("batch",) for scalar in diagnostics.values())
    # Wait to reduce the batch dimension until shard_map is called.
    loss_array = xarray_jax.unwrap_data(loss, require_jax=True)
    assert isinstance(loss_array, jax.Array)
    return loss_array, xarray_jax.jax_vars(diagnostics)

  @hk.transform
  def rollout_fn(data: Datasets, static_data: tuple[xr.Dataset, ...]) -> JAXLossAndDiagnostics:
    """The losses of each step of the rollouts, over (batch, step)."""
    inputs, targets, forcings = data
    loss, diagnostics = make_predictor(static_data).loss_per_step(inputs=inputs, targets=targets, forcings=forcings)
    return xarray_jax.jax_data(loss), xarray_jax.jax_vars(diagnostics)

  optimizer, schedule = get_optimizer(configs)
  gradient_norm_limit = get_gradient_norm_limit(configs)

  # Validation windows are read in this process (no Grain workers), only when the validation loss is computed.
  sections: dict[str, Any] = {
    "task": configs.task,
    "store": configs.dataset,
    "grain_dataset": configs.grain_dataset,
    "dataset": dataset,
  }
  init_sample = pipeline.get_init_sample(**sections)
  sections["devices_per_window"] = configs.policy.devices_per_window
  validation_dataset, rollout_dataset = None, None
  validation = configs.validation
  rollout = None if validation is None else validation.rollout
  if validation is not None:
    validation_dataset = pipeline.get_validation_dataset(**sections, num_samples=validation.num_samples)
    logger.info(f"Validation on {len(validation_dataset)} batches per process every {validation.interval_steps} steps.")
  if rollout is not None:
    rollout_dataset = pipeline.get_validation_dataset(**sections, num_samples=rollout.num_samples, steps=rollout.steps)
    logger.info(
      f"Rollouts of {rollout.steps} steps on {len(rollout_dataset)} batches per process every {rollout.interval_steps} "
      "steps."
    )

  ckpt_mngr = checkpoints.get_checkpoint_manager(train_path, configs.checkpoints, scored=configs.validation is not None)
  restored_step = None
  if restart_from_previous_checkpoint:
    restored_step = ckpt_mngr.latest_step()
    if restored_step is None:
      raise ValueError("Found no checkpoint to restore while restarting training.")
  start_step = first_step(restored_step)

  def open_train_stream(steps: int) -> pipeline.DatasetStream:
    """The training windows of this many autoregressive steps, shuffled in an order of their own."""
    logger.info(f"Training on {steps} autoregressive steps.")
    return pipeline.get_dataset_stream(
      **sections, seed=configs.seed + steps - 1, steps=steps, grain_runtime=grain_runtime
    )

  # The longest windows, only built: settings that do not allow them fail here and not when the curriculum gets there.
  longest = configs.autoregressive_steps_at(configs.training_steps - 1)
  pipeline.get_map_dataset(**sections, seed=configs.seed, steps=longest)
  steps = configs.autoregressive_steps_at(start_step)
  train_stream = open_train_stream(steps)
  # Saved with checkpoints and checked on restore, since Grain's iterator state depends on num_workers.
  grain_num_workers = checkpoints.gather_grain_num_workers(train_stream)
  train_iterator = iter(train_stream.dataset)
  # Closed in the finally below, also on errors before the loop: the Grain workers ignore SIGTERM.
  try:
    params = get_params(
      lambda rng_key, sample: loss_fn.init(rng_key, data=sample, static_data=static_data),
      init_sample,
      configs,
    )
    device_mesh = make_device_mesh(configs.policy.devices_per_window)
    params = jax.device_put(params, device=NamedSharding(mesh=device_mesh, spec=P()))
    opt_state = optimizer.init(params)
    opt_state = jax.device_put(opt_state, device=NamedSharding(mesh=device_mesh, spec=P()))

    if restored_step is not None:
      restored = checkpoints.restore_checkpoint(
        ckpt_mngr=ckpt_mngr,
        step=restored_step,
        # The iterator of other windows, if the number of autoregressive steps changes after the checkpoint, is not restored.
        train_iterator=train_iterator if configs.autoregressive_steps_at(restored_step) == steps else None,
        params=params,
        opt_state=opt_state,
        grain_num_workers=grain_num_workers,
      )
      train_iterator: pipeline.InputsTargetsForcingsIterator = restored.get("train_iterator", train_iterator)
      params: Params = restored["params"]
      opt_state: Params = restored["opt_state"]

    training_steps = configs.training_steps
    logger.info(f"Training for {training_steps=} starting at step {start_step}.")
    assert tensorboard_logdir is not None  # the option has a default
    tb_logger = TensorboardLogger(tensorboard_logdir)

    # The model is deterministic and ignores the rng; a key per step and device is passed for probabilistic variants.
    # Built inside jit from the seed and the step: the same on every process, and reproducible after a restart.
    def step_key(stream: int, step) -> jax.Array:
      return jax.random.fold_in(jax.random.fold_in(jax.random.key(configs.seed), stream), step)

    parallel_loss_fn = data_parallel(loss_fn.apply, device_mesh)
    parallel_eval_fn = data_parallel(loss_fn.apply, device_mesh)
    parallel_rollout_fn = data_parallel(rollout_fn.apply, device_mesh)

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_step(params, opt_state, step, data, static_data):
      def fsdp_loss_fn(params, data: Datasets, static_data: DatasetsOrDataArrays) -> JAXLossAndDiagnostics:
        loss, diagnostics = parallel_loss_fn(params, step_key(0, step), data, static_data)
        return jax.tree_util.tree_map(jax.numpy.mean, (loss, diagnostics))

      fsdp_grad_fn = jax.value_and_grad(fsdp_loss_fn, has_aux=True)
      (loss, diagnostics), grads = fsdp_grad_fn(params, data=data, static_data=static_data)
      # Before any clipping.
      diagnostics = {**diagnostics, "gradient_norm": optax.global_norm(grads)}
      updates, next_opt_state = optimizer.update(grads, opt_state, params)
      updated_params = optax.apply_updates(params, updates)

      return updated_params, next_opt_state, (loss, diagnostics)

    @jax.jit
    def eval_step(params, step, data, static_data):
      loss_and_diagnostics = parallel_eval_fn(params, step_key(1, step), data, static_data)
      return jax.tree_util.tree_map(jax.numpy.mean, loss_and_diagnostics)

    @jax.jit
    def rollout_step(params, step, data, static_data):
      losses = parallel_rollout_fn(params, step_key(2, step), data, static_data)
      return jax.tree_util.tree_map(lambda values: jax.numpy.mean(values, axis=0), losses)

    def validate(params, batches: grain.MapDataset, batch_fn: Callable) -> JAXLossAndDiagnostics:
      """Mean of the loss and diagnostics that batch_fn computes over the validation batches (all of the same size)."""
      # A thread pool and buffer of its own, in this process: read_threads windows are read ahead (Grain submits at most
      # prefetch_buffer_size reads at a time), and the pool is shut down after the last batch.
      assert validation is not None
      threads = validation.read_threads
      read_options = grain.ReadOptions(num_threads=threads, prefetch_buffer_size=threads)
      iterator = iter(batches.to_iter_dataset(read_options=read_options))
      metrics = []
      try:
        for batch_index in range(len(batches)):
          batch = next_batch_on_device(iterator, device_mesh=device_mesh)
          with jax.sharding.set_mesh(device_mesh):
            # Keys by batch, the same at every validation.
            # Waited for, so that the windows of the next batches do not pile up on the device.
            metrics.append(jax.block_until_ready(batch_fn(params, np.int32(batch_index), batch, static_data)))
      finally:
        iterator.close()
      return jax.tree_util.tree_map(lambda *values: jax.numpy.mean(jax.numpy.stack(values), axis=0), *metrics)

    def due(step: int, interval: int) -> bool:
      return (step + 1) % interval == 0 or step + 1 == training_steps

    compiled_train_step = None
    for current_step in range(start_step, training_steps):
      step_start = time.perf_counter()
      if configs.autoregressive_steps_at(current_step) != steps:
        # Longer windows, and a step compiled for them; parameters and optimizer state do not depend on their length.
        steps = configs.autoregressive_steps_at(current_step)
        train_iterator.close()
        train_stream = open_train_stream(steps)
        grain_num_workers = checkpoints.gather_grain_num_workers(train_stream)
        train_iterator = iter(train_stream.dataset)
        compiled_train_step = None
      batch = next_batch_on_device(
        train_iterator,
        device_mesh=device_mesh,
        mp_prefetch=train_stream.options.multiprocessing_options is not None,
      )
      data_end = time.perf_counter()
      with jax.sharding.set_mesh(device_mesh):
        if compiled_train_step is None:
          # Compile once explicitly to log the memory XLA plans for a step (device and host), then reuse it.
          compiled_train_step = train_step.lower(
            params, opt_state, np.int32(current_step), batch, static_data
          ).compile()
          memory.run_analysis_and_report(compiled_train_step)
        params, opt_state, train_metrics = compiled_train_step(
          params, opt_state, np.int32(current_step), batch, static_data
        )
      # Wait for the step, so that the timings below separate compute from checkpointing and logging.
      jax.block_until_ready(train_metrics)
      compute_end = time.perf_counter()
      validation_metrics, rollout_metrics = None, None
      scores = {}
      if validation is not None and validation_dataset is not None and due(current_step, validation.interval_steps):
        validation_metrics = jax.device_get(validate(params, validation_dataset, eval_step))
        scores[checkpoints.VALID_LOSS] = float(validation_metrics[0])
        logger.info(
          f"Step {current_step} validation: loss {validation_metrics[0]:.5f}, {time.perf_counter() - compute_end:.1f} s"
        )
      # All processes agree on the point at which to stop after a SIGTERM (JAX's preemption sync point, whose number must
      # grow). There are two in each step: before the rollouts, which take long and are then skipped, and after them.
      preempted = ckpt_mngr.reached_preemption(2 * current_step)
      if (
        not preempted
        and rollout is not None
        and rollout_dataset is not None
        and due(current_step, rollout.interval_steps)
      ):
        rollout_start = time.perf_counter()
        rollout_metrics = jax.device_get(validate(params, rollout_dataset, rollout_step))
        losses = rollout_metrics[0]
        scores[checkpoints.ROLLOUT_LOSS] = float(losses.mean())
        logger.info(
          f"Step {current_step} rollouts: loss {losses.mean():.5f}, first step {losses[0]:.5f}, last step "
          f"{losses[-1]:.5f}, {time.perf_counter() - rollout_start:.1f} s"
        )
      preempted = preempted or ckpt_mngr.reached_preemption(2 * current_step + 1)
      checkpoint_start = time.perf_counter()
      if preempted or due(current_step, configs.checkpoints.save_interval_steps):
        # Regular saves coincide with validation steps (checked by TrainingConfig), so they carry the best metric, unless
        # a preemption skipped the rollouts.
        checkpoints.save_checkpoint(
          ckpt_mngr=ckpt_mngr,
          step=current_step,
          train_iterator=train_iterator,
          params=params,
          opt_state=opt_state,
          grain_num_workers=grain_num_workers,
          metrics=scores if configs.checkpoints.best_metric in scores else None,
        )
      checkpoint_end = time.perf_counter()
      tb_logger.log(current_step, train_metrics, lr=float(schedule(current_step)))  # ty: ignore[invalid-argument-type]  # a scalar
      gradient_norm = float(train_metrics[1]["gradient_norm"])
      if gradient_norm > gradient_norm_limit:
        logger.warning(f"Step {current_step} gradient clipped: norm {gradient_norm:.3g}, limit {gradient_norm_limit:g}")
      if validation_metrics is not None:
        tb_logger.log(current_step, validation_metrics, prefix="valid")
      if rollout_metrics is not None:
        tb_logger.log_rollouts(current_step, rollout_metrics)
      # Parsed by the JUBE benchmark in clusters/jupiter/benchmarks/jube, keep the format in sync.
      step_end = time.perf_counter()
      logger.info(
        f"Step {current_step} timings: data {data_end - step_start:.3f} s, "
        f"compute {compute_end - data_end:.3f} s, checkpoint {checkpoint_end - checkpoint_start:.3f} s, "
        f"total {step_end - step_start:.3f} s, elapsed {step_end - start_time:.1f} s"
      )
      if preempted:
        ckpt_mngr.wait_until_finished()
        logger.warning(
          f"Preempted: saved step {current_step} ({time.perf_counter() - checkpoint_start:.1f} s), stopping without "
          f"saving the model. Resume with --continue (exit status {PREEMPTED_EXIT_STATUS})."
        )
        raise Preempted(current_step)
  finally:
    # Stops the Grain workers, which ignore SIGTERM (pipeline.ignore_sigterm).
    train_iterator.close()

  ckpt_mngr.wait_until_finished()
  final_step = ckpt_mngr.best_step()
  if final_step is None:
    final_step = ckpt_mngr.latest_step()
  if final_step is None:
    raise RuntimeError(f"No checkpoint in {train_path} to save the model from.")
  logger.info(f"Training finished, final model from step {final_step}.")
  restored = checkpoints.restore_checkpoint(ckpt_mngr=ckpt_mngr, step=final_step, params=params)
  save_model(
    output_path=output_path,
    configs=configs,
    task=task,
    scales=scales,
    graph=graphs.digest(),
    params=restored["params"],
    overwrite=overwrite,
  )
