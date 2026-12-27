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
"""Tests of the training command that run without GPUs: arguments, the restart step, the checkpoint settings and which
checkpoints the manager keeps."""

import os
import pathlib

import jax.numpy as jnp
import orbax.checkpoint as ocp
import pytest
from pydantic import ValidationError

from mobydick.config import read_configs
from mobydick.leviathan.model import Leviathan
from mobydick.models import MODELS
from mobydick.training import checkpoints as orbax_utils
from mobydick.training.commands import train
from mobydick.training.config import CheckpointConfig, TrainingConfig
from mobydick.training.loop import check_writable_paths, first_step

PRODUCTION_CONFIG = pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml"


def test_first_step():
  """A fresh run starts at 0; a checkpoint holds the state after its step, so a restored run continues after it."""
  assert first_step(None) == 0
  assert first_step(0) == 1
  assert first_step(499) == 500


def test_output_path_may_be_an_existing_directory(tmp_path):
  """The model is a directory: an existing one is accepted by the argument (--overwrite decides later), a file not."""
  model = tmp_path / "model"
  model.mkdir()
  train_dir = tmp_path / "train"
  train_dir.mkdir()
  context = train.make_context("train", [str(PRODUCTION_CONFIG), str(model), str(train_dir)])
  assert context.params["output_path"] == model
  with pytest.raises(Exception, match="is a file"):
    train.make_context("train", [str(PRODUCTION_CONFIG), str(PRODUCTION_CONFIG), str(train_dir)])


def test_only_a_saved_model_is_replaced(tmp_path):
  """With --overwrite, saving the model deletes the output directory and everything in it, so before training starts
  an existing output must be a saved model, and the output must not be or contain the checkpoint or TensorBoard
  directory: a mistyped argument would otherwise delete the checkpoints or other files after hours of training."""
  train_dir, tensorboard_dir = tmp_path / "runs" / "train", tmp_path / "runs" / "tb"
  for output in (tmp_path / "runs", train_dir, tensorboard_dir):
    with pytest.raises(ValueError, match="must not be or contain"):
      check_writable_paths(output, train_dir, tensorboard_dir, overwrite=True)
  other = tmp_path / "results"
  (other / "notes").mkdir(parents=True)
  with pytest.raises(FileExistsError, match="not a saved model"):
    check_writable_paths(other, train_dir, tensorboard_dir, overwrite=True)
  assert (other / "notes").is_dir()
  model = tmp_path / "model"
  (model / "params").mkdir(parents=True)
  (model / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group", "attributes": {"settings": {}}}')
  check_writable_paths(model, train_dir, tensorboard_dir, overwrite=True)
  with pytest.raises(FileExistsError, match="already exists"):
    check_writable_paths(model, train_dir, tensorboard_dir)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_saved_model_is_replaced_only_if_it_can_be_deleted(tmp_path):
  """Orbax replaces a saved model by deleting its directory tree and renaming a temporary directory written beside it,
  so the parent and every directory of the old model must be writable, checked before training: a writable model
  directory alone would pass, train for hours and then fail to save."""
  train_dir, tensorboard_dir = tmp_path / "train", tmp_path / "tb"
  models = tmp_path / "models"
  model = models / "model"
  (model / "params").mkdir(parents=True)
  (model / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group", "attributes": {"settings": {}}}')
  for locked in (models, model / "params"):
    locked.chmod(0o555)
    try:
      with pytest.raises(PermissionError, match="not writable"):
        check_writable_paths(model, train_dir, tensorboard_dir, overwrite=True)
    finally:
      locked.chmod(0o755)
  check_writable_paths(model, train_dir, tensorboard_dir, overwrite=True)


def _save(ckpt_mngr: ocp.CheckpointManager, step: int, valid_loss: float | None) -> None:
  metrics = None if valid_loss is None else {orbax_utils.VALID_LOSS: valid_loss}
  ckpt_mngr.save(
    step, args=ocp.args.Composite(params=ocp.args.PyTreeSave({"w": jnp.full(2, step)})), metrics=metrics, force=True
  )
  ckpt_mngr.wait_until_finished()


def test_latest_and_best_checkpoints_are_kept(tmp_path):
  """The latest checkpoints survive whatever their loss, the best by validation loss too; an unscored (preemption)
  checkpoint is kept only while it is among the latest."""
  checkpoints = CheckpointConfig(keep_latest=2, keep_best=1, enable_async_checkpointing=False)
  ckpt_mngr = orbax_utils.get_checkpoint_manager(tmp_path, checkpoints, scored=True)
  for step, loss in ((9, 0.5), (19, 0.2), (29, 0.4), (34, None), (39, 0.9)):
    _save(ckpt_mngr, step, loss)
  assert ckpt_mngr.all_steps() == [19, 34, 39]
  assert ckpt_mngr.latest_step() == 39
  assert ckpt_mngr.best_step() == 19
  _save(ckpt_mngr, 49, 0.95)
  assert ckpt_mngr.all_steps() == [19, 39, 49]
  ckpt_mngr.close()


def test_checkpoints_ranked_by_the_rollouts(tmp_path):
  """With best_metric = "rollout_loss" the best checkpoint is that of the best rollouts, although its one-step loss is not
  the lowest, as after training on several steps; one whose rollouts diverged (NaN) is never the best."""
  settings = CheckpointConfig(best_metric="rollout_loss", enable_async_checkpointing=False)
  ckpt_mngr = orbax_utils.get_checkpoint_manager(tmp_path, settings, scored=True)
  for step, one_step, rollout in ((9, 0.3, float("nan")), (19, 0.1, 2.0), (29, 0.2, 1.0), (39, 0.1, float("nan"))):
    metrics = {orbax_utils.VALID_LOSS: one_step, orbax_utils.ROLLOUT_LOSS: rollout}
    params = ocp.args.PyTreeSave({"w": jnp.full(2, step)})
    ckpt_mngr.save(step, args=ocp.args.Composite(params=params), metrics=metrics, force=True)
    ckpt_mngr.wait_until_finished()
  assert ckpt_mngr.all_steps() == [29, 39]
  assert ckpt_mngr.best_step() == 29
  ckpt_mngr.close()


def test_the_best_metric_can_change_when_continuing(tmp_path):
  """Checkpoints of a run ranked by the one-step loss, without rollouts, rank last once it is continued with
  best_metric = "rollout_loss": without that, the first save or the choice of the final model would fail."""
  old = CheckpointConfig(keep_best=2, enable_async_checkpointing=False)
  ckpt_mngr = orbax_utils.get_checkpoint_manager(tmp_path, old, scored=True)
  _save(ckpt_mngr, 9, 0.1)
  ckpt_mngr.close()
  new = old.model_copy(update={"best_metric": "rollout_loss"})
  ckpt_mngr = orbax_utils.get_checkpoint_manager(tmp_path, new, scored=True)
  for step, rollout in ((19, 1.0), (29, 2.0)):
    metrics = {orbax_utils.VALID_LOSS: 0.2, orbax_utils.ROLLOUT_LOSS: rollout}
    params = ocp.args.PyTreeSave({"w": jnp.full(2, step)})
    ckpt_mngr.save(step, args=ocp.args.Composite(params=params), metrics=metrics, force=True)
    ckpt_mngr.wait_until_finished()
  assert ckpt_mngr.all_steps() == [19, 29]
  assert ckpt_mngr.best_step() == 19
  ckpt_mngr.close()


def test_without_validation_the_latest_checkpoints_are_kept(tmp_path):
  checkpoints = CheckpointConfig(keep_latest=2, enable_async_checkpointing=False)
  ckpt_mngr = orbax_utils.get_checkpoint_manager(tmp_path, checkpoints, scored=False)
  for step in (9, 19, 29):
    _save(ckpt_mngr, step, None)
  assert ckpt_mngr.all_steps() == [19, 29]
  assert ckpt_mngr.best_step() == 29
  ckpt_mngr.close()


@pytest.mark.parametrize("path", sorted(PRODUCTION_CONFIG.parent.glob("*.toml")), ids=lambda path: path.name)
def test_shipped_training_configs_are_valid(path):
  """Every shipped training config validates (including its durations)."""
  TrainingConfig.model_validate(read_configs(path))


@pytest.mark.parametrize(("section", "key"), [("task", "input_duration"), ("grain_dataset", "target_lead_times")])
@pytest.mark.parametrize("duration", ["1d", "one day"])
def test_durations_must_parse_without_deprecated_units(section, key, duration):
  """Durations are checked when the config is read: lowercase "d" for days is deprecated by pandas (an error in pandas
  4, so a run would fail when it reads the first sample), and the config shipped it."""
  configs = read_configs(PRODUCTION_CONFIG)
  configs[section][key] = duration
  with pytest.raises(ValueError, match="duration"):
    TrainingConfig.model_validate(configs)


def test_the_model_comes_from_the_architecture_setting():
  """`[model] architecture` selects the model in MODELS, and the frozen settings carry the name into the saved model;
  configs without it train Leviathan, and an unknown name is rejected when the config is read, not after the data
  are loaded."""
  configs = read_configs(PRODUCTION_CONFIG)
  settings = TrainingConfig.model_validate(configs).model
  assert settings.architecture == "leviathan"
  assert MODELS[settings.architecture] is Leviathan
  with pytest.raises(ValidationError, match="frozen"):
    settings.latent_size = 1  # ty: ignore[invalid-assignment]
  del configs["model"]["architecture"]
  assert TrainingConfig.model_validate(configs).model.architecture == "leviathan"
  configs["model"]["architecture"] = "kraken"
  with pytest.raises(ValueError, match="architecture"):
    TrainingConfig.model_validate(configs)
