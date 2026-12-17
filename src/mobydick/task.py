# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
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
#
# Contains GraphCast's TaskConfig (graphcast.py), moved here from model.py and modified by Stefano Campanella for the
# ocean version of GraphCast (since 17 Dec 2026 pydantic settings, the `[task]` table); the changes are in the git
# history.
"""The task of a model: the variables it reads and predicts and its levels, the `[task]` table of a training config,
shared by the data pipeline, every model and the saved model."""

import warnings
from collections.abc import Iterable
from typing import Annotated, Literal

import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NonNegativeInt, model_validator


def _check_duration(value: str) -> str:
  # Deprecated units (e.g. "d" for days, an error in pandas 4) are rejected now rather than when the first sample is read.
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    try:
      pd.Timedelta(value)
    except (ValueError, Warning) as error:
      raise ValueError(f"{value!r} is not a valid duration (e.g. '1D', '24h'): {error}") from error
  return value


# A pandas duration, e.g. "1D" or "24h".
Duration = Annotated[str, AfterValidator(_check_duration)]


class LevelSlice(BaseModel):
  """Depth positions from start to stop by step, both included (xarray selects a slice of labels)."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  start: Annotated[int, Field(strict=True, ge=0)] | None = None
  stop: Annotated[int, Field(strict=True, ge=0)] | None = None
  step: Annotated[int, Field(strict=True, gt=0)] = 1

  @model_validator(mode="after")
  def check_bounds(self):
    if self.start is not None and self.stop is not None and self.start > self.stop:
      raise ValueError("level slice start must not exceed stop")
    return self


# Zero-based depth positions, all of them, or a slice of them.
Levels = tuple[NonNegativeInt, ...] | Literal["all"] | LevelSlice


# GraphCast includes the forcings within the input variables, but we do not.
# Conceptually, the distinction between inputs, forcings and targets is given by
#
#              +--------+-----------+
#              |  past  |  future   |
#  +-----------+--------+-----------+
#  | predictor | inputs | forcings  |
#  +-----------+--------+-----------+
#  | predicted |   //   |  targets  |
#  +-----------+--------+-----------+
#
# Hence, the inputs are the targets and the static variables (plus derived ones such as the year progress), and not
# targets + forcings + static variables as in GraphCast.
#
# Static variables (bathymetry, masks, ...) are input variables without a time dimension in the dataset: no field of
# the task marks them. Selecting the input times leaves them whole, and the model stacks every dimension other than
# batch, lat and lon into channels, so that a time-dependent input gives one channel per input time (and level), a
# static one a single channel (per level, e.g. a 3D mask), the same at every step of a rollout.
class Task(BaseModel):
  """Inputs, targets and forcings on which a model is trained and evaluated, at the given depth levels.

  Settings may select the levels as "all" or a slice; a model needs them resolved to positions (`resolve`).
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  input_variables: tuple[str, ...]
  target_variables: tuple[str, ...] = Field(description="The variables the model predicts")
  forcing_variables: tuple[str, ...]
  levels: Levels
  input_duration: Duration

  def resolve(self, levels: Iterable[int]) -> "Task":
    """The same task at the given depth positions, e.g. those of the dataset opened with the task's selection."""
    return self.model_copy(update={"levels": tuple(int(level) for level in levels)})

  @property
  def resolved_levels(self) -> tuple[int, ...]:
    """The depth positions of a resolved task."""
    if not isinstance(self.levels, tuple):
      raise TypeError(f"The task's levels {self.levels!r} are not resolved to depth positions (Task.resolve)")
    return self.levels
