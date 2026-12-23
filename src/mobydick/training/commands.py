# SPDX-FileCopyrightText: 2025 Stefano Campanella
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
"""The command moby-dick train."""

import logging
import os
import pathlib
import sys
import time

import click
import xarray as xr
from pydantic import ValidationError

from mobydick.cli import options
from mobydick.config import read_configs
from mobydick.data.grain_runtime import GRAIN_ENV_PREFIX, GrainRuntimeConfig
from mobydick.training import evaluation, loop
from mobydick.training.config import TrainingConfig

logger = logging.getLogger(__name__)


@click.command()
@click.argument(
  "config_path",
  required=True,
  type=click.Path(
    path_type=pathlib.Path,
    exists=True,
    dir_okay=False,
    resolve_path=True,
  ),
)
@click.argument(
  "output_path",
  required=True,
  type=click.Path(path_type=pathlib.Path, file_okay=False, writable=True, resolve_path=True),
)
@click.argument(
  "train_path",
  required=True,
  type=click.Path(path_type=pathlib.Path, file_okay=False, writable=True, resolve_path=True),
)
@click.option(
  "--continue",
  "restart_from_previous_checkpoint",
  help="Whether to continue previous training.",
  default=False,
  is_flag=True,
)
@click.option(
  "--overwrite/--no-overwrite",
  help="Whether to replace an existing saved model (OUTPUT_PATH).",
  default=False,
  is_flag=True,
)
@click.option(
  "--tensorboard-logdir",
  help="Tensorboard log directory.",
  default=pathlib.Path.cwd() / "tb_logdir",
  type=click.Path(path_type=pathlib.Path, resolve_path=True),
)
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def train(
  config_path: pathlib.Path,
  output_path: pathlib.Path,
  train_path: pathlib.Path,
  restart_from_previous_checkpoint: bool = False,
  overwrite: bool = False,
  tensorboard_logdir: pathlib.Path | None = None,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Train the model of CONFIG_PATH, writing checkpoints to TRAIN_PATH and the final model to the directory OUTPUT_PATH.

  A run stopped by a preemption (SIGTERM) saves a checkpoint and exits with status 75: resume it with --continue.
  """
  start_time = time.perf_counter()
  options.configure_logging(log_level)

  configs = read_configs(config_path, schema=TrainingConfig, overrides=overrides)
  try:
    grain_runtime = GrainRuntimeConfig()
  except ValidationError as error:
    raise click.ClickException(f"Invalid {GRAIN_ENV_PREFIX}* environment variables:\n{error}") from error
  logger.info(f"Using Grain runtime settings: {grain_runtime!r}")
  # The container image sets its own XLA_FLAGS, which take precedence over the host's: log what XLA actually gets.
  logger.info(f"Using XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r}")

  try:
    loop.run(
      configs,
      output_path,
      train_path,
      grain_runtime,
      restart_from_previous_checkpoint=restart_from_previous_checkpoint,
      overwrite=overwrite,
      tensorboard_logdir=tensorboard_logdir,
      start_time=start_time,
    )
  except loop.Preempted:
    sys.exit(loop.PREEMPTED_EXIT_STATUS)


@click.command()
@click.argument("config_path", type=click.Path(path_type=pathlib.Path, exists=True, dir_okay=False, resolve_path=True))
@click.argument("model_path", type=click.Path(path_type=pathlib.Path, exists=True, file_okay=False, resolve_path=True))
@click.argument("output_path", type=click.Path(path_type=pathlib.Path, file_okay=False, resolve_path=True))
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite OUTPUT_PATH if it exists.")
@options.SET_OPTION
@options.LOG_LEVEL_OPTION
def evaluate(
  config_path: pathlib.Path,
  model_path: pathlib.Path,
  output_path: pathlib.Path,
  overwrite: bool = False,
  overrides: tuple[str, ...] = (),
  log_level: str = "info",
):
  """Write the errors of the saved model MODEL_PATH over the validation days to OUTPUT_PATH, a small Zarr store.

  The mean squared error of each target variable, in its units, by day and level, of the model and of persistence; the
  root mean square errors over all days are printed. CONFIG_PATH and --set are those the model was trained with; the
  number of days is validation.num_samples. One process, on one GPU.
  """
  options.configure_logging(log_level)
  configs = read_configs(config_path, schema=TrainingConfig, overrides=overrides)
  if output_path.exists() and not overwrite:
    raise click.ClickException(f"{output_path} exists: pass --overwrite to replace it")
  # A mistyped path must not delete the model or a data store.
  if output_path.exists() and "forecast" not in xr.open_zarr(output_path).dims:
    raise click.ClickException(f"{output_path} is not the output of moby-dick evaluate: it is not replaced")
  errors = evaluation.evaluate(configs, model_path)
  errors.to_zarr(output_path, mode="w", zarr_format=3, consolidated=True)
  click.echo(evaluation.summary(errors))
