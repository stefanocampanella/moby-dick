# SPDX-FileCopyrightText: 2024 Stefano Campanella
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
"""The saved model, written at the end of training: a Zarr v3 directory with consolidated metadata, whose root group
holds the settings (attribute `settings`, JSON validated by `SavedModelSettings`) and the parameters (group `params`:
the parameter `name` of the Haiku module `path` is the array `params/<path>/<name>`, one chunk, compressed with Blosc).
The settings include the scales of the normalization, a few numbers per variable and level. Running the model also needs
the graph store it was trained on, and the sea fraction of the training store: normalized inputs are 0 outside the sea."""

import dataclasses
import datetime
import json
import logging
import pathlib
import shutil
import uuid

import jax
import numpy as np
import zarr
from jax.experimental import multihost_utils
from pydantic import BaseModel, ConfigDict, field_validator
from zarr.codecs import BloscCodec

from mobydick.data.stores import Scales
from mobydick.leviathan.config import LeviathanConfig
from mobydick.task import Task
from mobydick.training.config import TrainingConfig
from mobydick.training.predictor import Params

logger = logging.getLogger(__name__)

SETTINGS_ATTRIBUTE = "settings"
PARAMS_GROUP = "params"
_COMPRESSOR = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")


class SavedModelSettings(BaseModel):
  """What a saved model was trained with: the model's settings, the task at the depth positions it was trained on, and
  the normalization of its inputs and of the changes it predicts."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  model: LeviathanConfig
  task: Task
  # Inputs and forcings are given to the model as (x - mean) / std, except those of skip_names, as they are; it predicts
  # the daily change of a target over diff_std. Per statistic and variable: a number, or one per depth position.
  scales: dict[str, dict[str, float | list[float]]]
  skip_names: tuple[str, ...]
  input_differences: bool  # The states before the last are given as changes to the next one, over diff_std.
  # Whether the model computes in bfloat16 (float32 otherwise).
  bfloat16: bool
  # Which graphs (`ModelGraphs.digest`), what missing values are replaced by, how far ahead the model predicts and the
  # last day it was trained on.
  graph: str
  fill_value: float
  target_lead_times: str
  train_end: datetime.date
  description: str
  license: str

  @field_validator("task")
  @classmethod
  def check_levels_resolved(cls, task: Task) -> Task:
    if not isinstance(task.levels, tuple):  # A ValueError, which pydantic reports as a validation error.
      raise ValueError(f"the task's levels must be depth positions, got {task.levels!r}")  # noqa: TRY004
    return task


@dataclasses.dataclass(frozen=True)
class SavedModel:
  settings: SavedModelSettings
  params: Params


def get_settings(configs: TrainingConfig, task: Task, scales: Scales, graph: str) -> SavedModelSettings:
  """The settings to save with a model trained with `configs`, with its task at resolved levels, the scales used and the digest of
  its graphs."""
  return SavedModelSettings(
    model=configs.model,
    task=task,
    scales={
      statistic: {str(name): values.values.tolist() for name, values in dataset.items()}
      for statistic, dataset in scales._asdict().items()
    },
    skip_names=tuple(configs.normalization.skip_names),
    input_differences=configs.normalization.input_differences,
    bfloat16=configs.policy.bfloat16,
    graph=graph,
    fill_value=configs.mask.fill_value,
    target_lead_times=configs.grain_dataset.target_lead_times,
    train_end=configs.grain_dataset.train_end,
    description=configs.description,
    license=configs.license,
  )


def is_saved_model(path: pathlib.Path) -> bool:
  """Whether path is a directory written by save_model (a Zarr group with the settings attribute)."""
  metadata = path / "zarr.json"
  return metadata.is_file() and SETTINGS_ATTRIBUTE in json.loads(metadata.read_text()).get("attributes", {})


def _on_host(value) -> np.ndarray:
  """A host copy of a parameter. Across processes, training replicates the parameters, so each process holds whole
  copies: one is taken."""
  if isinstance(value, jax.Array) and not value.is_fully_addressable:
    if not value.is_fully_replicated:
      raise ValueError(f"Parameters must be replicated over the processes, got the sharding {value.sharding}")
    value = value.addressable_data(0)
  return np.asarray(value)


def _write(path: pathlib.Path, settings: SavedModelSettings, params: dict[str, dict[str, np.ndarray]]) -> None:
  root = zarr.open_group(
    path, mode="w-", zarr_format=3, attributes={SETTINGS_ATTRIBUTE: settings.model_dump(mode="json")}
  )
  for module, leaves in params.items():
    for name, value in leaves.items():
      root.create_array(
        f"{PARAMS_GROUP}/{module}/{name}",
        data=value,
        chunks=value.shape if value.size else "auto",
        compressors=[_COMPRESSOR],
      )
  zarr.consolidate_metadata(path)


def _move_into_place(temporary: pathlib.Path, output_path: pathlib.Path) -> None:
  """Replace output_path (a saved model, or a link to one) by the complete model in temporary: the old one is renamed
  aside, put back if the new one cannot take its place, and deleted only once it has."""
  backup = output_path.with_name(f".{output_path.name}.old-{uuid.uuid4().hex}")
  if output_path.exists() or output_path.is_symlink():
    output_path.rename(backup)  # A link is renamed itself, its target kept.
  try:
    temporary.rename(output_path)
  except BaseException:
    if backup.exists() or backup.is_symlink():
      backup.rename(output_path)
    raise
  if backup.is_symlink():
    backup.unlink()
  elif backup.exists():
    try:
      shutil.rmtree(backup)
    except OSError as error:
      logger.warning(f"The model is saved, but its previous version {backup} could not be deleted: {error}")


def save_model(
  output_path: pathlib.Path,
  configs: TrainingConfig,
  task: Task,
  scales: Scales,
  graph: str,
  params: Params,
  *,
  overwrite: bool = False,
) -> None:
  """Save the model's settings (with the scales it was trained with) and parameters to the directory output_path (an existing saved model is replaced with
  overwrite). Every process takes part (the parameters are global arrays); the first one writes, into a temporary
  directory beside output_path that takes its place when complete, so that an interrupted save leaves the previous
  model (or none), never a partial one."""
  settings = get_settings(configs, task, scales, graph)
  # Every process checks (a shared filesystem), so that none waits for a primary that failed; the barrier keeps the
  # primary from writing before all have checked.
  if output_path.exists() and not (overwrite and is_saved_model(output_path)):
    raise ValueError(f"{output_path} exists" + (" and is not a saved model" if overwrite else ": pass overwrite"))
  multihost_utils.sync_global_devices("save_model_checked")
  host_params = {module: {name: _on_host(value) for name, value in leaves.items()} for module, leaves in params.items()}
  if jax.process_index() == 0:
    logger.info(f"Saving the model to {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{uuid.uuid4().hex}")
    try:
      _write(temporary, settings, host_params)
      _move_into_place(temporary, output_path)
    finally:
      if temporary.exists():
        shutil.rmtree(temporary)
  multihost_utils.sync_global_devices("save_model")


def load_model(path: pathlib.Path) -> SavedModel:
  """Load a saved model, its parameters as numpy arrays on the host."""
  root = zarr.open_group(path, mode="r")
  params: dict[str, dict[str, np.ndarray]] = {}
  for array_path, node in zarr.open_group(path, mode="r", path=PARAMS_GROUP).members(max_depth=None):
    if isinstance(node, zarr.Array):
      # Parameter names have no "/": the rest is the module's path.
      module, name = array_path.rsplit("/", 1)
      params.setdefault(module, {})[name] = np.asarray(node[...])
  settings = SavedModelSettings.model_validate(root.attrs[SETTINGS_ATTRIBUTE])
  return SavedModel(settings=settings, params=params)
