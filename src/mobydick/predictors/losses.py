# SPDX-FileCopyrightText: 2023 DeepMind Technologies Limited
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
#
# Modified by Stefano Campanella for the ocean version of GraphCast; the changes are in the git history.
"""Loss functions (and terms for use in loss functions) used for weather."""

import functools
import math
from collections.abc import Callable, Hashable, Mapping
from typing import Any, Protocol

import jax.numpy as jnp
import numpy as np
import xarray as xr

from mobydick.xarray_utils import xarray_tree

LossAndDiagnostics = tuple[xr.DataArray, Mapping[Hashable, xr.DataArray]]


class LossFunction(Protocol):
  """A loss function.

  This is a protocol so it's fine to use a plain function which 'quacks like'
  this. This is just to document the interface.
  """

  def __call__(self, predictions: xr.Dataset, targets: xr.Dataset, **optional_kwargs) -> LossAndDiagnostics:
    """Computes a loss function.

    Args:
      predictions: Dataset of predictions.
      targets: Dataset of targets.
      **optional_kwargs: Implementations may support extra optional kwargs.

    Returns:
      loss: A DataArray with dimensions ('batch',) containing losses for each
        element of the batch. These will be averaged to give the final
        loss, locally and across replicas.
      diagnostics: Mapping of additional quantities to log by name alongside the
        loss. These will will typically correspond to terms in the loss. They
        should also have dimensions ('batch',) and will be averaged over the
        batch before logging.
    """


def weighted_mse(
  predictions: xr.Dataset,
  targets: xr.Dataset,
  per_variable_weights: Mapping[str, float] | None = None,
  levels_normalization_coord: str = "depth",
  weights_decreasing_with_level: bool = False,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> LossAndDiagnostics:
  """Variable-, area- and level-weighted, masked MSE loss (see get_weighted_loss)."""

  def squared_error(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    return (prediction - target) ** 2

  weighted_mse_fn = get_weighted_loss(
    squared_error,
    per_variable_weights=per_variable_weights,
    levels_normalization_coord=levels_normalization_coord,
    weights_decreasing_with_level=weights_decreasing_with_level,
    mask=mask,
    area=area,
  )
  return weighted_mse_fn(predictions, targets)


def weighted_tweedie_deviance(
  predictions: xr.Dataset,
  targets: xr.Dataset,
  per_variable_weights: Mapping[str, float] | None = None,
  levels_normalization_coord: str = "depth",
  weights_decreasing_with_level: bool = False,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
  p: float = 0.0,
) -> LossAndDiagnostics:
  """Variable-, area- and level-weighted, masked Tweedie deviance loss (see get_weighted_loss)."""

  def tweedie_deviance(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    assert prediction.shape == target.shape, "Predictions and targets shapes must match"

    return (2 / ((1 - p) * (2 - p))) * (
      target ** (2 - p) - 2 * (2 - p) * target * prediction ** (1 - p) + (1 - p) * prediction ** (2 - p)
    )

  weighted_tweedie_deviance_fn = get_weighted_loss(
    tweedie_deviance,
    per_variable_weights=per_variable_weights,
    levels_normalization_coord=levels_normalization_coord,
    weights_decreasing_with_level=weights_decreasing_with_level,
    mask=mask,
    area=area,
  )
  return weighted_tweedie_deviance_fn(predictions, targets)


def get_weighted_loss(
  loss_fn: Callable[[xr.DataArray, xr.DataArray], xr.DataArray],
  per_variable_weights: Mapping[str, float] | None = None,
  levels_normalization_coord: str = "depth",
  weights_decreasing_with_level: bool = False,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> Callable[[xr.Dataset, xr.Dataset], LossAndDiagnostics]:
  """Returns a Dataset function that computes the variable-, area- and level-weighted, masked loss of a loss function.

  Within a level, points are weighted by their sea area: `area` (training.loss_masks.get_sea_area) has the variables
  `surface` (lat, lon), for variables without levels, and `volume` (level, lat, lon), and the coordinate `thickness`
  along level. Without it, points count equally. Levels are weighted linearly in `levels_normalization_coord`, or in
  proportion to the layer thickness with "thickness" (the coordinate of `area`, or of the targets).
  """

  @functools.wraps(loss_fn)
  def weighted_loss(predictions: xr.Dataset, targets: xr.Dataset) -> LossAndDiagnostics:
    loss_per_variable_fn = get_weighted_loss_per_variable(
      loss_fn,
      levels_normalization_coord=levels_normalization_coord,
      weights_decreasing_with_level=weights_decreasing_with_level,
      mask=mask,
      area=area,
    )
    losses: xr.Dataset = xarray_tree.map_structure(loss_per_variable_fn, predictions, targets)
    return sum_per_variable_losses(dict(losses.data_vars), per_variable_weights)

  return weighted_loss


def get_weighted_loss_per_variable(
  loss_fn: Callable[[xr.DataArray, xr.DataArray], xr.DataArray],
  levels_normalization_coord: str = "depth",
  weights_decreasing_with_level: bool = False,
  mask: xr.DataArray | xr.Dataset | None = None,
  area: xr.Dataset | None = None,
) -> Callable[[xr.DataArray, xr.DataArray], xr.DataArray]:
  """Returns a DataArray function that computes the area-weighted, masked loss of a loss function (get_weighted_loss)."""

  @functools.wraps(loss_fn)
  def weighted_loss_per_variable_fn(prediction: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    loss = loss_fn(prediction, target)
    has_levels = "level" in target.dims
    cell_area = None if area is None else area["volume" if has_levels else "surface"]
    level_weights = None
    if has_levels:
      if levels_normalization_coord == "thickness":
        source = area if area is not None and "thickness" in area.coords else target
        level_weights = thickness_level_weights(source)
      else:
        level_weights = normalized_level_weights(
          target, coord=levels_normalization_coord, decreasing=weights_decreasing_with_level
        )
    variable_mask = mask[target.name] if isinstance(mask, xr.Dataset) else mask
    return _weighted_mean_preserving_batch(loss, variable_mask, cell_area, level_weights)

  return weighted_loss_per_variable_fn


def _weighted_mean_preserving_batch(
  loss: xr.DataArray,
  mask: xr.DataArray | None,
  cell_area: xr.DataArray | None,
  level_weights: xr.DataArray | None,
) -> xr.DataArray:
  """Area-weighted mean over the points of the mask, per level, then level-weighted mean over levels.

  Masked points do not count, so variables and levels are not down-weighted by their number of masked points; levels
  without points contribute 0.
  """
  # Sums in float32: xarray rejects bfloat16 in sums, which would also lose precision over many points. The result
  # has the dtype of the loss (Bfloat16Cast expects bfloat16).
  dtype = loss.dtype
  loss = loss.astype(np.float32)
  spatial = [d for d in loss.dims if d not in ("batch", "level")]
  weights = None if cell_area is None else cell_area.astype(np.float32)
  if mask is not None:
    loss = loss.where(mask, 0.0)
    weights = mask.astype(np.float32) if weights is None else weights * mask.astype(np.float32)
  if weights is None:
    per_level = loss.mean(spatial, skipna=False)
  else:
    total = (loss * weights).sum(spatial, skipna=False)
    # Sum of the weights over the dimensions of the loss: those the weights lack (e.g. time) count by their size.
    norm = weights.sum([d for d in spatial if d in weights.dims], skipna=False) * math.prod(
      loss.sizes[d] for d in spatial if d not in weights.dims
    )
    per_level = total / norm.where(norm > 0, 1.0)
  if level_weights is not None and "level" in per_level.dims:
    per_level = (per_level * level_weights.astype(np.float32)).mean("level", skipna=False)
  return per_level.astype(dtype)


def sum_per_variable_losses(
  per_variable_losses: Mapping[Hashable, xr.DataArray],
  weights: Mapping[Any, np.floating | float] | None = None,
) -> LossAndDiagnostics:
  """Weighted sum of per-variable losses."""
  weights = weights or {}
  if not set(weights.keys()).issubset(set(per_variable_losses.keys())):
    raise ValueError(
      "Passing a weight that does not correspond to any variable "
      f"{set(weights.keys()) - set(per_variable_losses.keys())}"
    )

  weighted_per_variable_losses = {
    name: jnp.array(weights.get(name, 1.0), dtype=loss.dtype) * loss for name, loss in per_variable_losses.items()
  }
  total = xr.concat(weighted_per_variable_losses.values(), dim="variable", join="exact").sum(
    dim="variable", skipna=False
  )
  return total, per_variable_losses


def normalized_level_weights(
  data: xr.DataArray, coord: str = "depth", w_min=1e-2, decreasing: bool = False
) -> xr.DataArray:
  """Compute weights from `coord` at each level.

  We ask that the weights are such that:
    1. w_i >= w_min >= 0.
    2. sum(w_i) = 1.
    3. w_i >= w_j iff coord_i >= coord_j when decreasing=False,
       or w_i >= w_j iff coord_i <= coord_j otherwise.

  Among all the possible ways to assign such weights, we choose `w_i = a * coord_i + b` with `min(w_i) = w_min`.
  """
  weights: xr.DataArray = data.coords[coord]
  if decreasing:
    weights = -weights
  assert 0 <= w_min < 1 / len(weights), "w_min must be in (0, 1/len(coord))"
  weights = (weights - weights.min()) / (weights.max() - weights.min())
  delta = w_min * weights.sum() / (1 - len(weights) * w_min)
  weights = delta + weights
  return weights / weights.sum()


def thickness_level_weights(data: xr.DataArray | xr.Dataset) -> xr.DataArray:
  """Level weights proportional to the layer thickness (the `thickness` coordinate along level), summing to 1."""
  if "thickness" not in data.coords:
    raise ValueError("Thickness level weights need the layer thickness of each level (the thickness coordinate)")
  thickness = data.coords["thickness"]
  return thickness / thickness.sum()
