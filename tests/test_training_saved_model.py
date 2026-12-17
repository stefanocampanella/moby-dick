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
"""The saved model: an Orbax directory with the parameters and the settings."""

import json
import pathlib

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec
from pydantic import ValidationError

from mobydick.config import read_configs
from mobydick.training.config import TrainingConfig
from mobydick.training.saved_model import SETTINGS_ITEM, SavedModelSettings, load_model, save_model

PRODUCTION_CONFIG = pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml"


@pytest.fixture
def configs(data_dir) -> TrainingConfig:
  return read_configs(PRODUCTION_CONFIG, TrainingConfig)


def _replicated_params() -> dict[str, dict[str, jax.Array]]:
  """Parameters as training holds them: global arrays replicated over every device."""
  replicated = NamedSharding(jax.make_mesh((jax.device_count(),), ("batch",)), PartitionSpec())
  rng = np.random.default_rng(0)
  values = {
    "leviathan/~_networks_builder/encoder_nodes_mesh_nodes_mlp/~/linear_0": {
      "w": rng.normal(size=(3, 4)).astype(np.float32),
      "b": np.zeros(4, np.float32),
    },
    "leviathan/~/mesh_gnn": {"w": rng.normal(size=(2, 4, 4)).astype(np.float32)},
  }
  return jax.tree.map(lambda value: jax.device_put(value, replicated), values)


def test_saved_models_round_trip(configs, tmp_path):
  """A model saved from parameters replicated over the training devices loads with the same values as host numpy
  arrays (whatever devices load it), and with its settings: the model's and the task at the levels it was trained
  on."""
  task = configs.task.resolve([0, 4, 8])
  params = _replicated_params()
  save_model(tmp_path / "model", configs, task, params)
  loaded = load_model(tmp_path / "model")
  assert loaded.settings.model == configs.model
  assert loaded.settings.task == task and loaded.settings.task.levels == (0, 4, 8)
  assert (loaded.settings.description, loaded.settings.license) == (configs.description, configs.license)
  assert jax.tree.structure(loaded.params) == jax.tree.structure(params)
  for saved, value in zip(jax.tree.leaves(params), jax.tree.leaves(loaded.params), strict=True):
    assert isinstance(value, np.ndarray)
    np.testing.assert_array_equal(value, np.asarray(saved))


def test_saved_models_are_replaced_only_with_overwrite(configs, tmp_path):
  """An existing model is kept unless overwrite is given (the training loop's --overwrite), and then replaced."""
  params = _replicated_params()
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), params)
  with pytest.raises(ValueError, match="exists"):
    save_model(tmp_path / "model", configs, configs.task.resolve([1]), params)
  save_model(tmp_path / "model", configs, configs.task.resolve([1]), params, overwrite=True)
  assert load_model(tmp_path / "model").settings.task.levels == (1,)


def test_saved_settings_are_validated(configs, tmp_path):
  """The settings are JSON that loading validates: a task whose levels are a selection ("all", a slice) instead of the
  depth positions the model was trained on, or an unknown key, is refused rather than loaded into a wrong model."""
  with pytest.raises(ValidationError, match="depth positions"):
    SavedModelSettings(
      model=configs.model, task=configs.task.model_copy(update={"levels": "all"}), description="", license=""
    )
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), _replicated_params())
  metadata = next((tmp_path / "model" / SETTINGS_ITEM).glob("metadata"))
  settings = json.loads(metadata.read_text())
  assert settings["task"]["levels"] == [0]
  metadata.write_text(json.dumps({**settings, "graph": "geometry/uniform_50km.nc"}))
  with pytest.raises(ValidationError, match="graph"):
    load_model(tmp_path / "model")
