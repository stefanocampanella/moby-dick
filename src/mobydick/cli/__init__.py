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
"""The command line, `moby-dick`: a click group whose commands are imported only when used.

Importing this package loads no command: `COMMANDS` names the module and attribute of each, imported when the command
runs or when --help lists the commands. So `moby-dick make-icosahedral-mesh` loads no JAX, and a command whose optional
dependencies are missing (make-ocean-mesh without the `mesh` extra) still shows in --help, saying what to install.
"""

import importlib
import pathlib

import click
from absl import flags

from mobydick.cli.banner import print_banner
from mobydick.config import DATA_DIR_ENVVAR, DATA_DIR_KEY

# Every command: name -> (module, attribute, extra that provides its dependencies or None).
COMMANDS = {
  "compute-climatology": ("mobydick.data.commands", "compute_climatology", None),
  "compute-mask": ("mobydick.data.commands", "compute_mask", None),
  "compute-scales": ("mobydick.data.commands", "compute_scales", None),
  "download": ("mobydick.data.commands", "download", None),
  "evaluate": ("mobydick.training.commands", "evaluate", None),
  "graph-statistics": ("mobydick.graph_statistics.commands", "graph_statistics_command", None),
  "make-icosahedral-mesh": ("mobydick.graphs.commands", "make_icosahedral_mesh", None),
  # gmsh and seamsh (GPL) only in the `mesh` extra: see mobydick.meshing.
  "make-ocean-mesh": ("mobydick.meshing.commands", "make_ocean_mesh", "mesh"),
  "make-training-store": ("mobydick.data.commands", "make_training_store", None),
  "train": ("mobydick.training.commands", "train", None),
}


# The top-level modules each extra installs (pyproject.toml).
OPTIONAL_DEPENDENCIES = {"mesh": {"gmsh", "seamsh"}}


def _missing_extra_command(name: str, extra: str, error: Exception) -> click.Command:
  """A stand-in for a command whose optional dependencies are not installed: it says which extra to install."""

  @click.command(name, context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
  def command():
    raise click.ClickException(f'{name} needs the {extra} extra ({error}): pip install "moby-dick[{extra}]"')

  command.help = f"(Not installed: needs the {extra} extra.)"
  command.short_help = command.help
  return command


class BannerGroup(click.Group):
  """A command group that prints the banner before parsing its arguments: every subcommand, --help and usage errors.
  The commands of COMMANDS are imported when first used.

  Shell completion makes contexts with resilient_parsing: no banner there, it would garble every completion.
  """

  def list_commands(self, ctx):
    return sorted(COMMANDS)

  def get_command(self, ctx, cmd_name):
    if cmd_name in COMMANDS and cmd_name not in self.commands:
      module, attribute, extra = COMMANDS[cmd_name]
      try:
        command = getattr(importlib.import_module(module), attribute)
      except ImportError as error:
        # Only a missing optional dependency, not a bug in the module.
        if extra is None or error.name not in OPTIONAL_DEPENDENCIES[extra]:
          raise
        command = _missing_extra_command(cmd_name, extra, error)
      except OSError as error:
        # An optional dependency whose native libraries are missing (gmsh's wheel without libGLU, say): help still
        # lists every command, and this one says why it cannot run.
        if extra is None:
          raise
        command = _missing_extra_command(cmd_name, extra, error)
      self.add_command(command, cmd_name)
    return super().get_command(ctx, cmd_name)

  def make_context(self, *args, **kwargs):
    if not kwargs.get("resilient_parsing"):
      print_banner()
    return super().make_context(*args, **kwargs)


@click.group(cls=BannerGroup)
@click.option(
  "--data-dir",
  type=click.Path(file_okay=False, path_type=pathlib.Path),
  default=".",
  envvar=DATA_DIR_ENVVAR,
  show_default=True,
  show_envvar=True,
  help="Data directory: the paths of inputs in the settings files are relative to it, unless absolute.",
)
@click.option(
  "--grain-worker-profiling/--grain-no-worker-profiling",
  default=False,
  type=bool,
  help="Start profiler servers in Grain multiprocessing workers.",
)
@click.option(
  "--grain-traceback-filtering",
  default="off",
  type=str,
  help="How grain should handle traceback filtering",
)
@click.option(
  "--grain-debug-mode/--grain-no-debug-mode",
  default=False,
  type=bool,
  help="Enable Grain debug mode",
)
@click.pass_context
def cli(
  context: click.Context,
  data_dir: pathlib.Path,
  grain_worker_profiling: bool,
  grain_traceback_filtering: str,
  grain_debug_mode: bool,
):
  """Moby-Dick: data preparation, meshes and training of deep-learning ocean circulation models."""
  context.meta[DATA_DIR_KEY] = data_dir
  # Grain reads absl flags, which raise if accessed before parsing (normally done by absl.app.run).
  flags.FLAGS.mark_as_parsed()
  # Grain defines its flags when imported, which only the commands that read data do; click imports the command
  # before calling this group, so they are defined for those commands and irrelevant to the others.
  grain_flags = {
    "grain_enable_multiprocess_worker_profiling": grain_worker_profiling,
    "grain_py_traceback_filtering": grain_traceback_filtering,
    "grain_py_debug_mode": grain_debug_mode,
  }
  for name, value in grain_flags.items():
    if name in flags.FLAGS:
      setattr(flags.FLAGS, name, value)
