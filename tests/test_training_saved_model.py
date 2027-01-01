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
"""The saved model: a Zarr directory with the parameters and the settings."""

import datetime
import json
import pathlib

import jax
import numpy as np
import pytest
import xarray as xr
from jax.sharding import NamedSharding, PartitionSpec
from pydantic import ValidationError

from mobydick.config import read_configs
from mobydick.data.stores import Scales
from mobydick.training import saved_model
from mobydick.training.config import TrainingConfig
from mobydick.training.saved_model import SETTINGS_ATTRIBUTE, SavedModelSettings, load_model, save_model

# Numbers float32 does not hold exactly.
SCALES = Scales(
  *(xr.Dataset({"thetao": ("level", np.array([x, 2 * x, 3 * x], np.float32)), "zos": x}) for x in (0.1, 1.3, 0.7))
)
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
  arrays (whatever devices load it), and with its settings: the model's, the task at the levels it was trained
  on, and the scales, without which its inputs and outputs have no meaning."""
  task = configs.task.resolve([0, 4, 8])
  params = _replicated_params()
  save_model(tmp_path / "model", configs, task, SCALES, "digest", params)
  loaded = load_model(tmp_path / "model")
  assert loaded.settings.model == configs.model
  assert loaded.settings.task == task and loaded.settings.task.levels == (0, 4, 8)
  assert loaded.settings.scales["diff_std"] == {"thetao": SCALES.diff_std["thetao"].values.tolist(), "zos": 0.7}
  assert loaded.settings.skip_names == tuple(configs.normalization.skip_names) and loaded.settings.bfloat16
  assert loaded.settings.graph == "digest" and loaded.settings.train_end == configs.grain_dataset.train_end
  assert (loaded.settings.description, loaded.settings.license) == (configs.description, configs.license)
  assert jax.tree.structure(loaded.params) == jax.tree.structure(params)
  for saved, value in zip(jax.tree.leaves(params), jax.tree.leaves(loaded.params), strict=True):
    assert isinstance(value, np.ndarray)
    np.testing.assert_array_equal(value, np.asarray(saved))


def test_saved_models_are_replaced_only_with_overwrite(configs, tmp_path):
  """An existing model is kept unless overwrite is given (the training loop's --overwrite), and then replaced."""
  params = _replicated_params()
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), SCALES, "digest", params)
  with pytest.raises(ValueError, match="exists"):
    save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params)
  save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)
  assert load_model(tmp_path / "model").settings.task.levels == (1,)
  (tmp_path / "other").mkdir()
  with pytest.raises(ValueError, match="not a saved model"):
    save_model(tmp_path / "other", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)


def test_an_interrupted_save_leaves_the_previous_model(configs, tmp_path, monkeypatch):
  """The model is written to a temporary directory beside the output and renamed when complete: a save that fails
  midway (a full disk, a killed job) leaves the previous model, and no partial one, in place."""
  params = _replicated_params()
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), SCALES, "digest", params)

  def fail(path, settings, host_params):
    path.mkdir()
    raise OSError("disk full")

  monkeypatch.setattr(saved_model, "_write", fail)
  with pytest.raises(OSError, match="disk full"):
    save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)
  assert sorted(path.name for path in tmp_path.iterdir()) == ["model"]
  assert load_model(tmp_path / "model").settings.task.levels == (0,)


def test_a_model_that_cannot_take_the_place_of_the_previous_one_leaves_it(configs, tmp_path, monkeypatch):
  """The previous model is renamed aside before the new one takes its place, and put back if that fails: replacing it
  never leaves part of the old model (its deletion comes last)."""
  params = _replicated_params()
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), SCALES, "digest", params)
  rename = pathlib.Path.rename

  def failing_rename(self, target):
    if ".tmp-" in self.name:
      raise OSError("rename failed")
    return rename(self, target)

  monkeypatch.setattr(pathlib.Path, "rename", failing_rename)
  with pytest.raises(OSError, match="rename failed"):
    save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)
  monkeypatch.undo()
  assert sorted(path.name for path in tmp_path.iterdir()) == ["model"]
  assert load_model(tmp_path / "model").settings.task.levels == (0,)


def test_a_link_to_a_saved_model_is_replaced_and_its_target_kept(configs, tmp_path):
  """With overwrite, an output that is a link to a saved model becomes the new model, and the model it pointed to is
  kept (it may be another run's)."""
  params = _replicated_params()
  save_model(tmp_path / "previous", configs, configs.task.resolve([0]), SCALES, "digest", params)
  (tmp_path / "model").symlink_to(tmp_path / "previous")
  save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)
  assert not (tmp_path / "model").is_symlink()
  assert load_model(tmp_path / "model").settings.task.levels == (1,)
  assert load_model(tmp_path / "previous").settings.task.levels == (0,)
  assert sorted(path.name for path in tmp_path.iterdir()) == ["model", "previous"]


def test_a_previous_model_that_cannot_be_deleted_is_left_aside(configs, tmp_path, monkeypatch, caplog):
  """The new model is in place before the previous one is deleted: if that fails, the save still succeeds, with a
  warning naming the leftover directory, rather than failing a finished training run."""
  params = _replicated_params()
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), SCALES, "digest", params)
  rmtree = saved_model.shutil.rmtree

  def failing_rmtree(path):
    if ".old-" in pathlib.Path(path).name:
      raise PermissionError("read-only")
    rmtree(path)

  monkeypatch.setattr(saved_model.shutil, "rmtree", failing_rmtree)
  save_model(tmp_path / "model", configs, configs.task.resolve([1]), SCALES, "digest", params, overwrite=True)
  assert load_model(tmp_path / "model").settings.task.levels == (1,)
  assert "could not be deleted" in caplog.text
  assert len([path for path in tmp_path.iterdir() if ".old-" in path.name]) == 1


def test_saved_settings_are_validated(configs, tmp_path):
  """The settings are JSON that loading validates: a task whose levels are a selection ("all", a slice) instead of the
  depth positions the model was trained on, or an unknown key, is refused rather than loaded into a wrong model."""
  with pytest.raises(ValidationError, match="depth positions"):
    SavedModelSettings(
      model=configs.model,
      task=configs.task.model_copy(update={"levels": "all"}),
      scales={},
      skip_names=(),
      input_differences=False,
      bfloat16=True,
      graph="digest",
      fill_value=0.0,
      target_lead_times="1D",
      train_end=datetime.date(2019, 6, 30),
      description="",
      license="",
    )
  save_model(tmp_path / "model", configs, configs.task.resolve([0]), SCALES, "digest", _replicated_params())
  metadata_path = tmp_path / "model" / "zarr.json"
  metadata = json.loads(metadata_path.read_text())
  settings = metadata["attributes"][SETTINGS_ATTRIBUTE]
  assert settings["task"]["levels"] == [0]
  metadata["attributes"][SETTINGS_ATTRIBUTE] = {**settings, "mesh": "geometry/uniform_50km.zarr"}
  metadata_path.write_text(json.dumps(metadata))
  with pytest.raises(ValidationError, match="mesh"):
    load_model(tmp_path / "model")
