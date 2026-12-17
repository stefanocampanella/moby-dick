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
"""Tests of the masked, area- and level-weighted losses: masked points do not count, per-variable masks, empty
levels, sea-area weights within a level, thickness level weights, and bfloat16 inputs (as inside the model).
"""

import numpy as np
import pytest
import xarray as xr

from mobydick.predictors import losses

LAT = np.linspace(-90.0, 90.0, 5)


def _data(levels: int = 2, value: float = 1.0) -> tuple[xr.Dataset, xr.Dataset]:
  """Predictions and targets with errors equal to the level index + 1 (squared: 1, 4, ...)."""
  shape = (1, 1, levels, LAT.size, 2)
  errors = np.broadcast_to(np.arange(1, levels + 1, dtype=np.float32)[None, None, :, None, None], shape)
  coords = {"lat": LAT, "lon": [0.0, 180.0], "level": np.arange(levels), "depth": ("level", 10.0 ** np.arange(levels))}
  dims = ("batch", "time", "level", "lat", "lon")
  targets = xr.Dataset({"x": (dims, np.full(shape, value, np.float32))}, coords=coords)
  predictions = xr.Dataset({"x": (dims, targets["x"].values + errors)}, coords=coords)
  return predictions, targets


def _loss(predictions, targets, mask=None, **options):
  loss, diagnostics = losses.weighted_mse(predictions, targets, mask=mask, **options)
  return float(loss.values[0]), {name: float(value.values[0]) for name, value in diagnostics.items()}


def test_a_full_mask_is_the_unmasked_mean():
  """A mask selecting all points gives the unmasked loss."""
  predictions, targets = _data()
  full = xr.DataArray(np.ones((LAT.size, 2), dtype=bool), dims=("lat", "lon"))
  assert _loss(predictions, targets, full)[0] == pytest.approx(_loss(predictions, targets)[0])


def test_masked_points_do_not_count():
  """A level with masked points keeps its per-point mean: masked points are not averaged in as zeros."""
  predictions, targets = _data()
  mask = xr.DataArray(np.ones((2, LAT.size, 2), dtype=bool), dims=("level", "lat", "lon"))
  mask[1, :, 1] = False
  # Corrupt the masked points: they must not matter.
  predictions["x"][0, 0, 1, :, 1] = 1e6
  masked, _ = _loss(predictions, targets, mask)
  unmasked, _ = _loss(*_data())
  assert masked == pytest.approx(unmasked)


def test_per_variable_masks():
  """Each variable is averaged over the points of its own mask."""
  predictions, targets = _data()
  predictions["y"], targets["y"] = predictions["x"] * 2, targets["x"]
  masks = xr.Dataset(
    {
      "x": xr.DataArray(np.ones((LAT.size, 2), dtype=bool), dims=("lat", "lon")),
      "y": xr.DataArray(np.array([[True, False]] * LAT.size), dims=("lat", "lon")),
    }
  )
  predictions["y"][..., 1] = 1e6
  _, diagnostics = _loss(predictions, targets, masks)
  _, reference = _loss(*_data())
  assert diagnostics["x"] == pytest.approx(reference["x"])
  assert np.isfinite(diagnostics["y"]) and diagnostics["y"] < 1e3


def test_a_level_without_points_contributes_zero():
  """A level without points adds 0 to the level-weighted mean."""
  predictions, targets = _data()
  mask = xr.DataArray(np.ones((2, LAT.size, 2), dtype=bool), dims=("level", "lat", "lon"))
  mask[1] = False
  only_first, _ = _loss(predictions, targets, mask)
  level_weights = losses.normalized_level_weights(targets["x"]).values
  assert only_first == pytest.approx(level_weights[0] * 1.0 / 2)


def test_bfloat16_losses():
  """Inside the model, predictions and targets are bfloat16: the masked mean is summed in float32 and returned in
  bfloat16, as the unmasked one (Bfloat16Cast expects it)."""
  import ml_dtypes

  predictions, targets = _data()
  mask = xr.DataArray(np.ones((LAT.size, 2), dtype=bool), dims=("lat", "lon"))
  loss, _ = losses.weighted_mse(predictions.astype(ml_dtypes.bfloat16), targets.astype(ml_dtypes.bfloat16), mask=mask)
  assert loss.dtype == ml_dtypes.bfloat16
  assert float(loss.values[0]) == pytest.approx(_loss(predictions, targets)[0], rel=1e-2)


def test_level_weights_follow_depth():
  """Level weights are linear in the depth of the levels, not in their positions."""
  _, targets = _data(levels=3)
  weights = losses.normalized_level_weights(targets["x"], decreasing=True).values
  depth = targets["depth"].values
  assert weights.sum() == pytest.approx(1.0)
  assert weights.min() == pytest.approx(1e-2)
  # Equal steps in depth give equal steps in weight: depths 1, 10, 100 are 9 and 90 apart.
  assert (weights[0] - weights[1]) / (weights[1] - weights[2]) == pytest.approx(
    (depth[1] - depth[0]) / (depth[2] - depth[1])
  )


def _area(levels: int = 2, thickness=None) -> xr.Dataset:
  """Sea areas of 1 everywhere but 3 at longitude 180, for the surface and every level, with layer thicknesses."""
  surface = np.ones((LAT.size, 2))
  surface[:, 1] = 3.0
  thickness = np.ones(levels) if thickness is None else np.asarray(thickness, float)
  return xr.Dataset(
    {
      "surface": (("lat", "lon"), surface),
      "volume": (("level", "lat", "lon"), np.broadcast_to(surface, (levels, *surface.shape))),
    },
    coords={"lat": LAT, "lon": [0.0, 180.0], "level": np.arange(levels), "thickness": ("level", thickness)},
  )


def test_points_weigh_by_their_sea_area():
  """Within a level, a point counts in proportion to its sea area: errors of 1 and 3 on cells of area 1 and 3 give
  (1 + 3 · 9) / 4 = 7 per level, not the unweighted 5; a point of area 0 (land) does not count."""
  predictions, targets = _data(levels=1)
  targets = targets.isel(level=0, drop=True)
  predictions = predictions.isel(level=0, drop=True)
  predictions["x"][..., 1] = targets["x"][..., 1] + 3.0
  area = _area(levels=1)
  assert _loss(predictions, targets, area=area)[0] == pytest.approx(7.0)
  assert _loss(predictions, targets)[0] == pytest.approx(5.0)
  land = area.assign(surface=area["surface"] * xr.DataArray([1.0, 0.0], dims="lon"))
  assert _loss(predictions, targets, area=land)[0] == pytest.approx(1.0)
  # Area and mask together: the mask still excludes its points.
  mask = xr.DataArray(np.array([[True, False]] * LAT.size), dims=("lat", "lon"))
  assert _loss(predictions, targets, mask, area=area)[0] == pytest.approx(1.0)


def test_thickness_level_weights():
  """With levels_normalization_coord = "thickness", levels weigh in proportion to their thickness (from the area's
  coordinate): squared errors 1 and 4 on layers 1 and 3 thick give (1 · 1 + 3 · 4) / 4, divided by the 2 levels as
  for the linear weights."""
  predictions, targets = _data()
  loss, _ = _loss(predictions, targets, area=_area(thickness=[1.0, 3.0]), levels_normalization_coord="thickness")
  assert loss == pytest.approx((1.0 * 1.0 + 3.0 * 4.0) / 4.0 / 2)
  np.testing.assert_allclose(losses.thickness_level_weights(_area(thickness=[1.0, 3.0])).values, [0.25, 0.75])
  with pytest.raises(ValueError, match="thickness"):
    _loss(predictions, targets, levels_normalization_coord="thickness")
