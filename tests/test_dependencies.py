# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests of the layout of the package: which subpackages may import which (read from the source with `ast`, imports
inside functions included), which stay free of JAX and of GPL code, and that settings reject unknown keys."""

import ast
import importlib
import inspect
import os
import pathlib
import subprocess
import sys

import pydantic
import pytest

SRC = pathlib.Path(__file__).parents[1] / "src"
PACKAGE = SRC / "mobydick"

# The parts of mobydick each part may import, besides itself. A part is a subpackage, a top-level module, or
# `cli.options` (the logging option the commands share). The CLI loads the commands by name, from strings.
EVERYTHING = {
  "cli",
  "cli.options",
  "config",
  "data",
  "geometry",
  "gnn",
  "graph_statistics",
  "graphs",
  "leviathan",
  "meshing",
  "models",
  "plotting",
  "predictors",
  "task",
  "training",
  "xarray_utils",
}
MODEL = {"gnn", "predictors", "graphs", "geometry", "task", "xarray_utils"}
ALLOWED = {
  "__init__": set(),
  "__main__": {"cli"},
  "config": set(),
  "task": set(),
  "cli.options": set(),
  "cli": {"cli.options", "config"},
  "xarray_utils": set(),
  "gnn": set(),
  "geometry": {"config"},
  "graphs": {"geometry", "config", "cli.options"},
  "graph_statistics": {"graphs", "geometry", "config", "cli.options"},
  "meshing": {"graphs", "geometry", "config", "cli.options"},
  "data": {"config", "task", "geometry", "xarray_utils", "cli.options"},
  "predictors": {"xarray_utils", "task"},
  "leviathan": MODEL,
  "models": MODEL | {"leviathan"},
  "plotting": EVERYTHING - {"training", "cli", "cli.options"},
  "training": EVERYTHING - {"meshing", "cli"},
}
# Parts that must not load JAX or the libraries built on it: the mesh commands and the graph statistics run without
# it, and the mesh image has none.
WITHOUT_JAX = {"geometry", "graphs", "graph_statistics", "meshing", "config", "task", "cli", "cli.options"}
JAX_LIBRARIES = {"jax", "jaxlib", "haiku", "chex", "optax", "orbax", "grain", "flax"}
GPL_LIBRARIES = {"gmsh", "seamsh"}


def _part(module: str) -> str:
  """The part of mobydick a dotted module name belongs to (mobydick.cli.options is `cli.options`)."""
  parts = module.split(".")[1:]
  if not parts:
    return "__init__"
  if parts[:2] == ["cli", "options"]:
    return "cli.options"
  return parts[0]


def _module(path: pathlib.Path) -> str:
  parts = path.relative_to(SRC).with_suffix("").parts
  return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path: pathlib.Path) -> list[str]:
  """Every module the file imports, anywhere in it, as dotted names; `from a import b` gives `a.b`, which is a
  module or a name in `a` (either way it belongs to the part of `a.b`). The package has no relative imports."""
  names = []
  for node in ast.walk(ast.parse(path.read_text())):
    if isinstance(node, ast.Import):
      names += [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
      assert not node.level, f"relative import in {path}"
      names += [f"{node.module}.{alias.name}" for alias in node.names]
  return names


SOURCES = sorted(PACKAGE.rglob("*.py"))


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_imports_follow_the_dependency_rules(path):
  """Each part imports only the parts it may (ALLOWED): e.g. the data pipeline no model or training code, the graphs
  no data code, so that the packages can be read, tested and installed in layers (the training image has no gmsh,
  the mesh image no JAX)."""
  part = _part(_module(path))
  imported = {_part(name) for name in _imports(path) if name.startswith("mobydick.")} - {part}
  assert imported <= ALLOWED[part], f"{part} may not import {sorted(imported - ALLOWED[part])}"


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_jax_and_gpl_code_stay_where_they_belong(path):
  """No JAX in the parts the mesh image runs, and gmsh and seamsh only in the meshing modules other than their
  settings (the `mesh` extra, GPL), so that the training image holds no GPL code."""
  module = _module(path)
  libraries = {name.split(".")[0] for name in _imports(path)}
  if _part(module) in WITHOUT_JAX:
    assert not libraries & JAX_LIBRARIES, f"{module} imports {sorted(libraries & JAX_LIBRARIES)}"
  if _part(module) != "meshing" or module == "mobydick.meshing.config":
    assert not libraries & GPL_LIBRARIES, f"{module} imports {sorted(libraries & GPL_LIBRARIES)}"


CONFIG_MODULES = sorted(path for path in PACKAGE.rglob("config.py") if path.parent != PACKAGE)


@pytest.mark.parametrize("path", CONFIG_MODULES, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_settings_import_only_settings(path):
  """A package's config.py imports, of mobydick, only other config.py (other packages' and mobydick/config.py, which
  reads settings files) and mobydick.task (the `[task]` settings, shared with the models): settings can be read and
  checked without the code they configure."""
  imported = [name for name in _imports(path) if name.startswith("mobydick.")]
  assert all("config" in name.split(".")[1:3] or name.split(".")[1] == "task" for name in imported), imported


# Settings that forward their extra keys: to xarray.open_dataset and to an optax transformation.
FORWARDING = {"mobydick.data.config.ReadConfig", "mobydick.training.config.NamedOptaxConfig"}


@pytest.mark.parametrize("path", CONFIG_MODULES, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_settings_reject_unknown_keys(path):
  """Every settings class forbids unknown keys, so that a misspelt key in a TOML file fails instead of being ignored
  (pydantic's default; `extra` is not inherited by nested models), except those that forward them."""
  module = importlib.import_module(_module(path))
  classes = [
    cls
    for cls in vars(module).values()
    if inspect.isclass(cls) and issubclass(cls, pydantic.BaseModel) and cls.__module__ == module.__name__
  ]
  assert classes
  for cls in classes:
    expected = "allow" if f"{cls.__module__}.{cls.__qualname__}" in FORWARDING else "forbid"
    assert cls.model_config.get("extra") == expected, f"{cls.__qualname__}: extra={cls.model_config.get('extra')!r}"


@pytest.mark.parametrize("module", ["mobydick.cli", "mobydick.meshing.config", "mobydick.graphs.graph_store"])
def test_light_modules_load_no_jax(module):
  """The command line (before a command runs), the mesh settings and the graph stores load no JAX, Grain or Orbax:
  `moby-dick --help` and the mesh commands start fast, and the graph stores can be read without the training stack.
  Checked in a fresh interpreter, as this one has loaded everything."""
  code = (
    f"import sys, {module}; "
    "print(sorted({name.split('.')[0] for name in sys.modules} & {'jax', 'grain', 'orbax', 'haiku', 'optax'}))"
  )
  result = subprocess.run(
    [sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": str(SRC)}
  )
  assert result.stdout.strip() == "[]"
