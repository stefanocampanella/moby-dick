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
"""The saved model, written at the end of training: an Orbax directory with the parameters (item `params`, an Orbax
tree) and the settings (item `settings`, JSON validated by `SavedModelSettings`). The graphs the model was trained on
stay in their graph file, and the residual scales in tendency_std: running the model needs both."""

import dataclasses
import logging
import pathlib

import jax
import numpy as np
import orbax.checkpoint as ocp
from pydantic import BaseModel, ConfigDict, field_validator

from mobydick.leviathan.config import LeviathanConfig
from mobydick.task import Task
from mobydick.training.config import TrainingConfig
from mobydick.training.predictor import Params

logger = logging.getLogger(__name__)

# The items of the directory: `params` and `settings` (a subdirectory holding the JSON file `metadata`).
SETTINGS_ITEM = "settings"


class SavedModelSettings(BaseModel):
  """What a saved model was trained with: the model's settings and the task, at the depth positions it was trained on."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  model: LeviathanConfig
  task: Task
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


def is_saved_model(path: pathlib.Path) -> bool:
  """Whether path is a directory written by save_model (it has the settings item)."""
  return (path / SETTINGS_ITEM / "metadata").is_file()


def _checkpointer() -> ocp.Checkpointer:
  return ocp.Checkpointer(
    ocp.CompositeCheckpointHandler(params=ocp.PyTreeCheckpointHandler(), settings=ocp.JsonCheckpointHandler())
  )


def save_model(
  output_path: pathlib.Path, configs: TrainingConfig, task: Task, params: Params, *, overwrite: bool = False
) -> None:
  """Save the model's settings and parameters to the directory output_path (replaced with overwrite). Every process
  takes part (the parameters are global arrays); the primary one writes."""
  settings = SavedModelSettings(
    model=configs.model, task=task, description=configs.description, license=configs.license
  )
  logger.info(f"Saving the model to {output_path}")
  with _checkpointer() as checkpointer:
    checkpointer.save(
      output_path.absolute(),
      args=ocp.args.Composite(
        params=ocp.args.PyTreeSave(params), settings=ocp.args.JsonSave(settings.model_dump(mode="json"))
      ),
      force=overwrite,
    )


def load_model(path: pathlib.Path) -> SavedModel:
  """Load a saved model, its parameters as numpy arrays on the host, whatever devices it was trained on."""
  path = path.absolute()
  with _checkpointer() as checkpointer:
    metadata = checkpointer.metadata(path).item_metadata["params"].tree
    restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata)
    restored = checkpointer.restore(
      path,
      args=ocp.args.Composite(
        params=ocp.args.PyTreeRestore(restore_args=restore_args), settings=ocp.args.JsonRestore()
      ),
    )
  return SavedModel(settings=SavedModelSettings.model_validate(restored["settings"]), params=restored["params"])
