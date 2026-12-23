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
"""Tests of the predictor built from the training settings (mobydick.training.predictor.get_predictor): what the model is
given and what its loss measures, with a recorder in place of the model."""

import haiku as hk
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from mobydick.predictors import base
from mobydick.training import predictor as predictor_module
from mobydick.xarray_utils import xarray_jax

LAT, LON, LEVEL = np.array([-10.0, 10.0]), np.array([0.0, 120.0, 240.0]), [0, 1]
COORDINATES = {"level": LEVEL, "lat": LAT, "lon": LON}
LAND = (1, 2)


class _Recorder(base.Predictor):
  """A model that records its inputs and predicts a normalized change of 0."""

  seen: dict[str, tuple[np.ndarray, np.dtype]]

  def __init__(self, **_):
    pass

  def __call__(self, inputs, targets_template, forcings, **_):
    _Recorder.seen = {
      str(name): (np.asarray(xarray_jax.unwrap_data(values).astype(jnp.float32)), values.dtype)
      for name, values in {**inputs.data_vars, **forcings.data_vars}.items()
    }
    return xr.zeros_like(targets_template)

  def loss_and_predictions(self, inputs, targets, forcings, **_):
    predictions = self(inputs, targets, forcings)
    loss = (targets["so"].astype(np.float32) ** 2).mean(["time", "level", "lat", "lon"]).astype(targets["so"].dtype)
    return (loss, {"so": loss}), predictions


@pytest.fixture
def run(training_configs, monkeypatch):
  """Run the loss of the predictor of the training settings, changed by keywords, on salinity (raw or anomalies), with a
  land column where the store holds 0; return the inputs the model saw and the loss."""
  monkeypatch.setitem(predictor_module.MODELS, "leviathan", _Recorder)
  sea = np.ones((2, 2, 3), bool)
  sea[(slice(None), *LAND)] = False
  masks = xr.Dataset(
    {"surface": (("lat", "lon"), sea[0]), "volume": (("level", "lat", "lon"), sea)}, coords=COORDINATES
  )

  def field(values, day) -> xr.DataArray:
    values = np.where(sea, values, 0.0).astype(np.float32)[None, None]
    coordinates = {"time": np.array([day], "timedelta64[D]"), **COORDINATES}
    return xarray_jax.DataArray(jnp.asarray(values), dims=("batch", "time", "level", "lat", "lon"), coords=coordinates)

  def run_loss(state, change, mean, std, diff_std, *, bfloat16=True, **normalization):
    configs = training_configs.model_copy(deep=True)
    configs.policy.bfloat16 = bfloat16
    for name, value in normalization.items():
      setattr(configs.normalization, name, value)
    by_level = lambda values: xr.Dataset({"so": ("level", np.array(values, np.float32))}, coords={"level": LEVEL})
    built = lambda: predictor_module.get_predictor(
      configs,
      None,  # ty: ignore[invalid-argument-type]  # The recorder needs neither task nor graphs.
      None,  # ty: ignore[invalid-argument-type]
      by_level(mean),
      by_level(std),
      xr.Dataset({"so": masks["volume"]}),
      by_level(diff_std),
      sea_masks=masks,
    )
    inputs, targets = xr.Dataset({"so": field(state, 0)}), xr.Dataset({"so": field(state + change, 1)})
    loss = hk.transform(lambda: built().loss(inputs, targets, xr.Dataset())[0])
    result = loss.apply(loss.init(None), None)
    return _Recorder.seen["so"], float(np.asarray(xarray_jax.unwrap_data(result).astype(jnp.float32))[0])

  return run_loss


STATE = np.arange(12.0).reshape(2, 2, 3) / 10 + 34.0
CHANGE = np.full((2, 2, 3), 0.01)


def test_the_model_sees_normalized_inputs(run):
  """The model is given (x - mean) / std of each level, and 0 on land, where the store has 0 and the mean is 34."""
  (values, dtype), _ = run(STATE, CHANGE, mean=[34.5, 35.0], std=[0.5, 2.0], diff_std=[0.01, 0.01], bfloat16=False)
  expected = (STATE - np.array([34.5, 35.0])[:, None, None]) / np.array([0.5, 2.0])[:, None, None]
  expected[(slice(None), *LAND)] = 0.0
  np.testing.assert_allclose(values[0, 0], expected, atol=1e-4)
  assert dtype == np.float32


def test_precision(run):
  """The model runs in bfloat16 unless the settings say float32: the control of the experiment on raw fields, whose daily
  changes bfloat16 may not resolve."""
  arguments = {"mean": [34.0, 34.0], "std": [1.0, 1.0], "diff_std": [0.01, 0.01]}
  assert run(STATE, CHANGE, **arguments)[0][1] == jnp.bfloat16
  assert run(STATE, CHANGE, **arguments, bfloat16=False)[0][1] == np.float32


def test_anomalies_and_raw_fields_have_the_same_loss(run):
  """The same change measured on raw fields and on their anomalies gives the same loss when both use the same residual
  scales, although their inputs are normalized by different ones: the two models can be compared by their losses."""
  normal = 34.0 + np.linspace(-1, 1, 12).reshape(2, 2, 3)
  residual = {"diff_std": [0.02, 0.005], "bfloat16": False}
  _, raw = run(STATE, CHANGE, mean=[34.0, 34.0], std=[1.0, 1.0], **residual)
  _, anomaly = run(STATE - normal, CHANGE, mean=[0.0, 0.0], std=[0.1, 0.1], **residual)
  sea = 5 / 6
  assert raw == pytest.approx(sea * ((0.01 / 0.02) ** 2 + (0.01 / 0.005) ** 2) / 2, rel=1e-2)
  assert anomaly == pytest.approx(raw, rel=1e-2)


def test_skipped_variables_reach_the_model_as_they_are(run):
  """A variable of skip_names is not normalized, although its scales exist."""
  (values, _), _ = run(
    STATE, CHANGE, mean=[34.0, 34.0], std=[0.1, 0.1], diff_std=[1.0, 1.0], skip_names=["so"], bfloat16=False
  )
  np.testing.assert_allclose(values[0, 0, 0, 0], STATE[0, 0], rtol=1e-6)


def test_compressed_inputs(run):
  """With asinh the model sees asinh of the normalized values, still 0 on land, and the loss of the same prediction does
  not change: runs with and without it can be compared."""
  arguments = {"mean": [30.0, 30.0], "std": [0.1, 0.1], "diff_std": [0.01, 0.01], "bfloat16": False}
  (linear, _), first = run(STATE, CHANGE, **arguments)
  (compressed, _), second = run(STATE, CHANGE, **arguments, asinh=["so"])
  np.testing.assert_allclose(compressed, np.arcsinh(linear), rtol=1e-5)
  assert not compressed[(..., *LAND)].any() and linear.max() > 40
  assert first == second
