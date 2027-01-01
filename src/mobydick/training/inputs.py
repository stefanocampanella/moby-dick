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
"""What training and evaluation read before the first batch: the graphs, the training store at the task levels, the scales
and the points that count."""

import logging
from typing import NamedTuple

import numpy as np
import xarray as xr

from mobydick.data import stores
from mobydick.data.stores import Scales
from mobydick.geometry.grid import check_grid_coordinates
from mobydick.graphs.model_graphs import ModelGraphs
from mobydick.task import Task
from mobydick.training.config import TrainingConfig
from mobydick.training.loss_masks import get_loss_masks, get_sea_area, get_sea_masks, sea_points_outside_the_grid_mask
from mobydick.training.predictor import get_graphs

logger = logging.getLogger(__name__)


class ModelInputs(NamedTuple):
  """The dataset is lazy; the task has its levels resolved; `scales.diff_std` normalizes the residuals; the loss masks are
  per target variable and level, the sea areas and masks per level and for the surface."""

  graphs: ModelGraphs
  dataset: xr.Dataset
  task: Task
  scales: Scales
  loss_masks: xr.Dataset
  sea_area: xr.Dataset
  sea_masks: xr.Dataset


def read_inputs(configs: TrainingConfig) -> ModelInputs:
  """Read the inputs of the settings, and check that they belong together (grid, scales and store)."""
  graphs = get_graphs(configs)
  grid = graphs.grid
  dataset = stores.get_dataset(configs.dataset, configs.task.levels)
  check_grid_coordinates(f"The dataset {configs.dataset.path}", dataset, grid)
  task = configs.task.resolve(dataset.level.values)
  scales = stores.get_scales(configs.normalization.scales, configs.task.levels)
  stores.check_scales(
    scales, dataset, (*task.input_variables, *task.forcing_variables), configs.normalization.skip_names
  )
  if configs.normalization.residual_scales is not None:
    residual_scales = stores.get_scales(configs.normalization.residual_scales, configs.task.levels)
    scales = scales._replace(diff_std=residual_scales.diff_std)
  changing = set(task.target_variables)
  if configs.normalization.input_differences:
    changing |= set(task.input_variables) - set(configs.normalization.skip_names)
  stores.check_residual_scales(scales.diff_std, dataset, changing)
  # Within a level, the loss weighs each point by its sea area (the cell geometry of the store, at all its levels).
  sea_area = get_sea_area(stores.get_dataset(configs.dataset, "all"), dataset.level.values)
  sea_masks = get_sea_masks(sea_area)
  # Per target variable and level: sea points decoded from the mesh.
  decoded = graphs.decoded_grid_mask()
  if undecoded := int(np.sum(np.asarray(grid.mask, dtype=bool) & ~decoded)):
    logger.info(
      f"{undecoded} grid nodes are too far from the mesh to be decoded: they are left out of the loss and predicted as "
      "their input"
    )
  loss_masks = get_loss_masks(sea_masks, dataset[list(task.target_variables)], grid, decoded)
  if outside := sea_points_outside_the_grid_mask(sea_masks, grid):
    logger.warning(
      f"{outside} sea points of the store are outside the mask of {configs.graph.path}: they are neither "
      "predicted nor in the loss. Was the graph store made with the mask of the dataset?"
    )
  return ModelInputs(graphs, dataset, task, scales, loss_masks, sea_area, sea_masks)
