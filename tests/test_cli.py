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
"""Tests of the command group (mobydick.cli): every command is found, and none is imported before it is used."""

import importlib
import os
import subprocess
import sys

import click
import pytest

from mobydick.cli import COMMANDS, cli


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_every_command_is_found(name):
  """Each entry of COMMANDS names an importable click command, so a module moved or renamed without updating the
  registry fails here and not when a user runs the command (commands of a missing extra are skipped)."""
  module, attribute, extra = COMMANDS[name]
  if extra is not None:
    pytest.importorskip("seamsh", reason=f"needs the {extra} extra")
  command = getattr(importlib.import_module(module), attribute)
  assert isinstance(command, click.Command)
  assert cli.get_command(click.Context(cli), name) is command


def test_importing_the_cli_imports_no_command():
  """`import mobydick.cli` loads none of the command modules (in a fresh interpreter: this process imported them
  above), so a command imports only its own dependencies: make-icosahedral-mesh does not load the training code."""
  modules = sorted({module for module, _, _ in COMMANDS.values()})
  probe = f"import sys, mobydick.cli; print(sorted(set({modules!r}) & set(sys.modules)))"
  environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
  result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=environment)
  assert result.stdout.strip() == "[]"
