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
"""Tests of the options shared by the commands (mobydick.cli.options)."""

import importlib
import logging

import pytest

from mobydick.cli import COMMANDS, options


def test_configure_logging():
  """The root logger gets the level given by name (the --log-level option)."""
  root = logging.getLogger()
  level, handlers = root.level, root.handlers[:]
  try:
    options.configure_logging("warning")
    assert root.level == logging.WARNING
    options.configure_logging("debug")
    assert root.level == logging.DEBUG
  finally:
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_every_command_takes_overrides(name):
  """Every command that reads settings accepts --set, so that an ablation needs no copy of a settings file."""
  module, attribute, extra = COMMANDS[name]
  if extra is not None:
    pytest.importorskip("gmsh", exc_type=ImportError)
  command = getattr(importlib.import_module(module), attribute)
  assert "overrides" in {parameter.name for parameter in command.params}
