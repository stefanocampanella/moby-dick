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
import dataclasses
import logging
import signal
from functools import partial

import grain.python as grain
import jax
import numpy as np
import pandas as pd
import xarray as xr
from grain.experimental import pick_performance_config
from grain.python import DatasetIterator, IterDataset

# Importing grain_runtime also patches Grain's debug-mode specs for xarray (in workers too, which import this module).
from mobydick.data import config as data_config
from mobydick.data.grain_runtime import GRAIN_ENV_PREFIX, GrainOptions, GrainRuntimeConfig
from mobydick.data.source import (
  InputsTargetsForcings,
  TrainingStoreSource,
)
from mobydick.data.stores import level_selection
from mobydick.data.windows import _get_steps_per_window, _get_time_resolution, extract_inputs_targets_forcings
from mobydick.task import Levels, Task
from mobydick.xarray_utils import xarray_jax

logger = logging.getLogger(__name__)

InputsTargetsForcingsIterator = DatasetIterator[InputsTargetsForcings]
InputsTargetsForcingsIterDataset = IterDataset[InputsTargetsForcings]


@dataclasses.dataclass(frozen=True)
class DatasetStream:
  """An IterDataset with the Grain options it was built with (e.g. num_workers, which checkpoints depend on)."""

  dataset: InputsTargetsForcingsIterDataset
  options: GrainOptions


def get_dataset_stream(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
  seed: int,
  steps: int = 1,
  grain_runtime: GrainRuntimeConfig | None = None,
  devices_per_window: int = 1,
) -> DatasetStream:
  """Return the training stream of the training store, opened with the task levels (get_dataset), with the targets and
  forcings of `steps` consecutive steps of the model.

  Grain options come from grain_runtime (MOBYDICK_GRAIN_* environment variables by default), unless
  grain_dataset.pick_performance_config is set.
  """
  grain_runtime = GrainRuntimeConfig() if grain_runtime is None else grain_runtime
  map_dataset = get_map_dataset(
    task=task,
    store=store,
    grain_dataset=grain_dataset,
    dataset=dataset,
    seed=seed,
    steps=steps,
    devices_per_window=devices_per_window,
  )
  options = get_grain_options(grain_dataset.pick_performance_config, map_dataset, grain_runtime)
  return DatasetStream(to_dataset_iterator(map_dataset, options), options)


def get_lead_times(target_lead_times: str, steps: int) -> list[pd.Timedelta]:
  """The lead times of `steps` consecutive steps of a model that predicts `target_lead_times` ahead."""
  return [step * pd.Timedelta(target_lead_times) for step in range(1, steps + 1)]


def process_group(devices_per_window: int) -> tuple[int, int]:
  """The index of this process's share of the windows, and the number of shares: the processes whose devices share windows
  read the same ones. They are consecutive, like the devices in `mobydick.training.parallel.make_device_mesh`."""
  local = jax.local_device_count()
  processes = max(1, devices_per_window // local)
  if max(devices_per_window, local) % min(devices_per_window, local) or jax.process_count() % processes:
    raise ValueError(
      f"Groups of {devices_per_window} devices do not fit {jax.process_count()} processes of {local} devices each"
    )
  return jax.process_index() // processes, jax.process_count() // processes


def get_map_dataset(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
  seed: int,
  steps: int = 1,
  devices_per_window: int = 1,
) -> grain.MapDataset:
  """Build the shuffled, batched and extracted MapDataset of the store, opened with the task levels (get_dataset)."""
  resolved = task.resolve(dataset.level.values)
  lead_times = get_lead_times(grain_dataset.target_lead_times, steps)

  # Split the dataset "causally": train on windows up to train_end, later ones are held out for validation and testing.
  # The source reopens the store in each Grain worker, with the same levels and split.
  datasource = _get_source(store, task.levels, dataset, resolved, lead_times, end_date=str(grain_dataset.train_end))

  index, count = process_group(devices_per_window)
  map_dataset = (
    grain.MapDataset.source(_FlatSource(datasource))
    .map(_unflatten_sample)
    .repeat(num_epochs=None)
    .shuffle(seed=seed)
    .slice(slice(index, None, count))
  )
  return _batch_and_extract(map_dataset, grain_dataset.local_batch_size, lead_times, resolved)


def get_init_sample(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
) -> InputsTargetsForcings:
  """The first training window, with a batch of one: model parameters depend only on the shapes of the variables, not
  on their values, the batch size or the number of steps."""
  resolved = task.resolve(dataset.level.values)
  lead_times = get_lead_times(grain_dataset.target_lead_times, 1)
  source = _get_source(store, task.levels, dataset, resolved, lead_times, end_date=str(grain_dataset.train_end))
  return _extract(source[0], lead_times, resolved)


def _get_source(
  store: data_config.StoreConfig,
  levels: Levels,
  dataset: xr.Dataset,
  task: Task,
  target_lead_times: list[pd.Timedelta],
  start_date: str | None = None,
  end_date: str | None = None,
) -> TrainingStoreSource:
  """Windows of the store between start_date and end_date (included), as long as one input and target period."""
  resolution = pd.Timedelta(_get_time_resolution(dataset))
  if len(target_lead_times) > 1 and pd.Timedelta(task.input_duration) > resolution != target_lead_times[0]:
    # The predictions are appended to the inputs, whose times are `resolution` apart.
    raise ValueError(
      f"Several steps of {target_lead_times[0]} cannot follow inputs of more than one time, {resolution} apart: use one "
      "input time, or steps of that length"
    )
  return TrainingStoreSource(
    store.path,
    levels=level_selection(levels),
    start_date=start_date,
    end_date=end_date,
    io_threads=store.io_threads,
    window_size=_get_steps_per_window(
      dataset=dataset,
      input_duration=task.input_duration,
      target_lead_times=target_lead_times,
    ),
  )


def _get_validation_windows(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
  num_samples: int,
  steps: int = 1,
  devices_per_window: int = 1,
) -> "_Subset":
  """The windows of get_validation_dataset, those of every process."""
  resolved = task.resolve(dataset.level.values)
  times = dataset["time"].values
  held_out = times[times >= np.datetime64(pd.Timestamp(grain_dataset.train_end) + pd.Timedelta(days=1))]
  if held_out.size == 0:
    raise ValueError(f"No timesteps after train_end {grain_dataset.train_end}")
  end_date = None if grain_dataset.validation_end is None else str(grain_dataset.validation_end)
  datasource = _get_source(
    store,
    task.levels,
    dataset,
    resolved,
    get_lead_times(grain_dataset.target_lead_times, steps),
    start_date=str(held_out[0]),
    end_date=end_date,
  )
  global_batch_size = process_group(devices_per_window)[1] * grain_dataset.local_batch_size
  num_samples = -(-num_samples // global_batch_size) * global_batch_size
  if num_samples > len(datasource):
    raise ValueError(f"{num_samples} validation windows requested, the validation period has {len(datasource)}")
  indices = np.linspace(0, len(datasource) - 1, num_samples).round().astype(int)
  return _Subset(datasource, indices.tolist())


def get_validation_times(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
  num_samples: int,
) -> np.ndarray:
  """The time of the target of each window of get_validation_dataset, in order (those of every process)."""
  windows = _get_validation_windows(
    task=task, store=store, grain_dataset=grain_dataset, dataset=dataset, num_samples=num_samples
  )
  return windows.last_times()


def get_validation_dataset(
  *,
  task: Task,
  store: data_config.StoreConfig,
  grain_dataset: data_config.GrainDatasetConfig,
  dataset: xr.Dataset,
  num_samples: int,
  steps: int = 1,
  devices_per_window: int = 1,
) -> grain.MapDataset:
  """Validation batches after grain_dataset.train_end, up to validation_end (inclusive; the end of the store without
  it): num_samples windows of `steps` steps of the model, evenly spaced, in order. The days after validation_end are a test period, never read here.

  The windows depend only on the store and the settings (not on the seed or mesh), so validation losses of different
  runs are comparable. Each process gets every n-th window, for n processes or groups of them that share windows; the
  number of windows is rounded up to a multiple of the global batch size.
  """
  windows = _get_validation_windows(
    task=task,
    store=store,
    grain_dataset=grain_dataset,
    dataset=dataset,
    num_samples=num_samples,
    steps=steps,
    devices_per_window=devices_per_window,
  )
  index, count = process_group(devices_per_window)
  map_dataset = grain.MapDataset.source(_FlatSource(windows)).map(_unflatten_sample).slice(slice(index, None, count))
  lead_times = get_lead_times(grain_dataset.target_lead_times, steps)
  return _batch_and_extract(map_dataset, grain_dataset.local_batch_size, lead_times, task.resolve(dataset.level.values))


class _FlatSource(grain.RandomAccessDataSource):
  """Expose xarray sample arrays to Grain's multiprocessing transport.

  Grain's shared-memory handling does not use the custom JAX pytree
  registrations for xarray objects. Passing datasets directly would therefore
  hide their arrays from shared-memory transport and restoration. Flattening
  with JAX exposes those arrays as ordinary list elements, while the tree
  definition retains the structure and xarray metadata needed to rebuild them.

  Pair this adapter with `_unflatten_sample` in the pipeline before applying
  transformations that expect datasets. Random access and length are unchanged.
  """

  def __init__(self, source: grain.RandomAccessDataSource):
    """Wrap a source whose samples are registered JAX pytrees."""
    self._source = source

  def __len__(self):
    return len(self._source)

  def __getitem__(self, record_key):  # ty: ignore[invalid-method-override]
    """Return array leaves and reconstruction metadata for one source sample."""
    # Use JAX's registry to traverse xarray containers, not Grain's traversal.
    return jax.tree_util.tree_flatten(self._source[record_key])

  def __repr__(self) -> str:
    return f"{self.__class__.__name__}(source={self._source!r})"


def _unflatten_sample(flat_sample):
  """Rebuild a sample flattened by `_FlatSource` using its JAX tree definition."""
  leaves, treedef = flat_sample
  # The tree definition restores dataset structure and coordinates around leaves.
  return jax.tree_util.tree_unflatten(treedef, leaves)


class _Subset(grain.RandomAccessDataSource):
  """The records of a source at the given indices, in their order."""

  def __init__(self, source: TrainingStoreSource, indices: list[int]):
    self._source = source
    self._indices = indices

  def __len__(self) -> int:
    return len(self._indices)

  def __getitem__(self, record_key):  # ty: ignore[invalid-method-override]
    return self._source[self._indices[record_key.__index__()]]

  def last_times(self) -> np.ndarray:
    """The last time of each window."""
    return self._source.last_times()[self._indices]


def _batch_and_extract(
  map_dataset: grain.MapDataset, local_batch_size: int, target_lead_times: list[pd.Timedelta], task: Task
) -> grain.MapDataset:
  """Batch local_batch_size samples per device, then split them into inputs, targets and forcings."""
  if local_batch_size > 1:
    logger.info(f"Batching {local_batch_size} samples per device.")
    map_dataset = map_dataset.batch(
      batch_size=local_batch_size,
      drop_remainder=True,
      batch_fn=partial(xr.concat, dim="batch"),
    )

  # Extract once per batch, before prefetch/device transfer.
  return map_dataset.map(partial(_extract, target_lead_times=target_lead_times, task=task))


def _extract(window: xr.Dataset, target_lead_times: list[pd.Timedelta], task: Task) -> InputsTargetsForcings:
  """Split a window (or batch of windows) into inputs, targets and forcings of the task."""
  return extract_inputs_targets_forcings(
    window,
    input_variables=task.input_variables,
    target_variables=task.target_variables,
    forcing_variables=task.forcing_variables,
    levels=None,
    input_duration=task.input_duration,
    target_lead_times=target_lead_times,
    to_jax=False,
  )


def get_grain_options(
  pick_config: data_config.PerformanceConfig | None,
  grain_dataset: grain.MapDataset,
  grain_runtime: GrainRuntimeConfig,
) -> GrainOptions:
  """Return Grain options from grain_runtime, or picked at runtime with pick_config (grain_dataset.pick_performance_config
  of the settings) if given."""
  if pick_config is None:
    return grain_runtime.options()
  else:
    # pick_performance_config needs to measure the size of elements drawn from a DatasetIterator. However, the current
    # implementation of _get_element_size_bytes in grain/_src/python/dataset/transformations/prefetch_autotune.py
    # does not work with xarray datasets. We get around the issue by flattening the dataset beforehand.
    flatten_dataset_iterator = grain_dataset.map(jax.tree_util.tree_flatten).to_iter_dataset()
    logger.info(
      f"Picking dataset iterator performance configurations ({pick_config=}); "
      f"{GRAIN_ENV_PREFIX}* reader and multiprocessing settings are ignored."
    )
    performance_config = pick_performance_config(
      ds=flatten_dataset_iterator,
      **pick_config.model_dump(),
    )
    assert performance_config.read_options is not None
    options = GrainOptions(performance_config.read_options, performance_config.multiprocessing_options)
    logger.warning(
      f"pick_performance_config chose num_workers={options.num_workers} at runtime. Grain's iterator state depends "
      "on num_workers: restoring a checkpoint saved with a different value fails. The choice may differ between "
      f"runs or machines; for resumable training, set {GRAIN_ENV_PREFIX}NUM_WORKERS and disable "
      "pick_performance_config."
    )
    return options


def ignore_sigterm(worker_index: int, num_workers: int) -> None:
  """Grain worker initializer: ignore SIGTERM, so that workers keep serving batches until the main process stops them.

  A job scheduler sends SIGTERM to every process before a time limit; the main process then saves a checkpoint and
  closes the iterator, which stops the workers (closing is required: interpreter exit stops daemon processes with
  SIGTERM).
  """
  del worker_index, num_workers
  signal.signal(signal.SIGTERM, signal.SIG_IGN)


def to_dataset_iterator(
  grain_dataset: grain.MapDataset,
  options: GrainOptions,
) -> InputsTargetsForcingsIterDataset:
  """Convert a MapDataset to an IterDataset with the given reader and (optional) multiprocessing options."""
  read_options, mp_options = options.read_options, options.multiprocessing_options
  logger.info(f"Using read options: {read_options}")
  dataset_iterator = grain_dataset.to_iter_dataset(read_options=read_options)
  if mp_options is not None:
    logger.info(f"Using multiprocessing prefetch with options: {mp_options}")
    # Make arrays contiguous for shared-memory transport and flatten xarray containers so Grain can
    # replace arrays with shared-memory metadata when checkpointing the prefetch buffer.
    dataset_iterator = (
      grain_dataset.map(lambda value: xarray_jax.wrap_data(value, to_jax=False, np_contiguous=True))
      .map(jax.tree_util.tree_flatten)
      .to_iter_dataset(read_options=read_options)
      .mp_prefetch(options=mp_options, worker_init_fn=ignore_sigterm)
      .map(_unflatten_sample)
    )

  return dataset_iterator
