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
"""Tests of the training settings (mobydick.training.config): the shipped configs and the sections they no longer
accept."""

import pathlib

import pytest

from mobydick.config import read_configs
from mobydick.training.config import CheckpointConfig, CurriculumConfig, TrainingConfig

PRODUCTION_CONFIG = pathlib.Path(__file__).parents[1] / "configs" / "training" / "production_run.toml"


def test_shipped_training_configs_are_valid(data_dir):
  """The training configs validate and read, in the data directory, the store and its scales bound by
  scripts/train.sh and a graph store of the geometry directory (which holds the grid mask: scripts/train.sh binds no
  mask)."""
  for path in PRODUCTION_CONFIG.parent.glob("*.toml"):
    configs = read_configs(path, schema=TrainingConfig)
    assert configs.dataset.path == str(data_dir / "dataset")
    assert configs.normalization.scales == str(data_dir / "scales") and configs.normalization.residual_scales is None
    assert configs.graph.path.startswith(str(data_dir / "geometry")) and configs.graph.path.endswith(".zarr")


@pytest.mark.parametrize("section", ["climatology", "anomaly_std"])
def test_statistics_of_the_old_dataloader_are_rejected(training_configs, section):
  """The raw-data statistics of the previous dataloader are no longer accepted in training configs."""
  with pytest.raises(ValueError, match=section):
    TrainingConfig.model_validate({**training_configs.model_dump(), section: {"path": "/data/" + section}})


def test_save_interval_must_be_a_multiple_of_the_validation_interval():
  """Checkpoints are ranked by validation loss, so with [validation] every regular save must fall on a validation step;
  without it any interval is fine."""
  configs = read_configs(PRODUCTION_CONFIG)
  configs["autoregressive_steps"] = 1
  configs["checkpoints"]["best_metric"] = "valid_loss"
  configs["checkpoints"]["save_interval_steps"] = 300
  configs["validation"]["interval_steps"] = 250
  with pytest.raises(ValueError, match="multiple of"):
    TrainingConfig.model_validate(configs)
  del configs["validation"]
  TrainingConfig.model_validate(configs)


def test_ranking_by_rollouts_needs_them_at_every_save():
  """With best_metric = "rollout_loss" every regular checkpoint needs the loss of the rollouts: without them, or saved at
  other steps, the final model would be chosen among the few that have it, or none."""
  configs = read_configs(PRODUCTION_CONFIG)
  configs["autoregressive_steps"] = 1
  configs["checkpoints"]["best_metric"] = "rollout_loss"
  TrainingConfig.model_validate(configs)
  configs["validation"]["rollout"]["interval_steps"] = 1000
  with pytest.raises(ValueError, match=r"multiple of validation\.rollout"):
    TrainingConfig.model_validate(configs)
  del configs["validation"]["rollout"]
  with pytest.raises(ValueError, match="needs a"):
    TrainingConfig.model_validate(configs)


def test_the_curriculum_counts_from_its_first_step():
  """One autoregressive step before first_step, then `every` training steps on 2, on 3, … and the rest on up_to."""
  curriculum = CurriculumConfig(first_step=3, every=2, up_to=4)
  assert [curriculum.steps_at(step) for step in range(11)] == [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]


def test_a_curriculum_must_be_completed_and_scored_by_the_rollouts():
  """A run that ends before its last phase, or whose final model is the best on one step (likely one from before the
  curriculum), would throw the curriculum away without an error; so would a fixed number of steps ranked on one."""
  configs = read_configs(PRODUCTION_CONFIG)
  configs["training_steps"] = 4000
  configs["autoregressive_steps"] = {"first_step": 1000, "every": 1000, "up_to": 4}
  configs["checkpoints"]["best_metric"] = "rollout_loss"
  TrainingConfig.model_validate(configs)
  with pytest.raises(ValueError, match="ends before the last phase"):
    TrainingConfig.model_validate({**configs, "training_steps": 3999})
  configs["checkpoints"]["best_metric"] = "valid_loss"
  for steps in (configs["autoregressive_steps"], 2):
    with pytest.raises(ValueError, match="rollout_loss"):
      TrainingConfig.model_validate({**configs, "autoregressive_steps": steps})


def test_unknown_checkpoint_settings_are_rejected():
  """Orbax's own retention keys (max_to_keep) are not settings of ours: retention is keep_latest and keep_best."""
  with pytest.raises(ValueError, match="max_to_keep"):
    CheckpointConfig.model_validate({"max_to_keep": 3})


@pytest.mark.parametrize(("names", "message"), [(["waves"], "neither inputs nor forcings"), (["deptho"], "skip_names")])
def test_asinh_names_are_checked(training_configs, names, message):
  """asinh applies to inputs and forcings of the task that are normalized: a misspelt name would leave the ablation
  without effect, silently."""
  settings = training_configs.model_dump()
  settings["normalization"]["asinh"] = ["thetao"]
  assert TrainingConfig.model_validate(settings).normalization.asinh == ["thetao"]
  settings["normalization"]["asinh"] = names
  with pytest.raises(ValueError, match=message):
    TrainingConfig.model_validate(settings)
