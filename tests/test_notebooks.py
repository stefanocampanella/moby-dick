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
"""Tests of the format of the notebooks (notebooks/*.py, jupytext). They are not run here: they need the data."""

import ast
import pathlib
import subprocess

import pytest

REPOSITORY = pathlib.Path(__file__).parents[1]
NOTEBOOKS = sorted((REPOSITORY / "notebooks").glob("*.py"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebooks_are_jupytext_files(path):
  """Every notebook is valid Python in jupytext's percent format, with the header Jupyter opens it by, and starts with a
  title."""
  text = path.read_text()
  ast.parse(text)
  assert "format_name: percent" in text.split("# ---")[1]
  assert "\n# %% [markdown]\n# # " in text


def test_no_notebook_with_outputs_is_committed():
  """Executed .ipynb files stay out of the repository: their outputs make diffs unreadable and the history heavy."""
  files = subprocess.run(["git", "ls-files", "*.ipynb"], cwd=REPOSITORY, capture_output=True, text=True, check=False)
  if files.returncode:
    pytest.skip("not a git checkout")
  assert not files.stdout.split()
