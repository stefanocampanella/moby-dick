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
"""The stores training reads: the standardized anomalies (opened lazily) and tendency_std, with the task levels."""

import logging

import numpy as np
import xarray as xr

from mobydick.data.config import Levels, LevelSliceConfig
from mobydick.data.source import LevelSelection, open_standardized_anomalies, select_levels
from mobydick.training.config import TrainingConfig

logger = logging.getLogger(__name__)


def level_selection(levels: Levels) -> LevelSelection:
  if isinstance(levels, LevelSliceConfig):
    return slice(levels.start, levels.stop, levels.step)
  if levels == "all":
    return slice(None)
  return list(levels)


def get_dataset(configs: TrainingConfig) -> xr.Dataset:
  """Open the standardized anomaly store lazily, with the task levels and all timesteps."""
  logger.info(f"Opening standardized anomalies from {configs.dataset.path}")
  return open_standardized_anomalies(
    configs.dataset.path, level_selection(configs.task.levels), io_threads=configs.dataset.io_threads
  )


def get_tendency_std(configs: TrainingConfig) -> xr.Dataset:
  """Load the tendency_std written by moby-dick compute-tendency-std, with the task levels.

  It is 0 where a series is constant (including outside the masks of the variables): those points are excluded from
  the loss (`get_loss_masks`) and predicted as their input. Missing values are an error.
  """
  logger.info(f"Loading tendency_std from {configs.tendency_std.path}")
  read_configs = configs.tendency_std.read.model_dump(exclude_unset=True)
  tendency_std = xr.open_dataset(configs.tendency_std.path, **read_configs)
  tendency_std = select_levels(tendency_std, level_selection(configs.task.levels)).load()
  for name, values in tendency_std.data_vars.items():
    if not np.isfinite(values.values).all() or (values.values < 0).any():
      raise ValueError(
        f"tendency_std of {name} has missing or negative values: write it with moby-dick compute-tendency-std"
      )
  return tendency_std
