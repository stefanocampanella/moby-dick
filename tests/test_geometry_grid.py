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
"""Tests of the model's grid (mobydick.geometry.grid)."""

import numpy as np

from mobydick.geometry.grid import get_grid


def test_grid(mask_path, inputs):
  """get_grid returns the latitudes, longitudes and boolean (lat, lon) mask of the mask store, as numpy arrays."""
  grid = get_grid(mask_path)
  np.testing.assert_array_equal(grid.lat, inputs[0]["lat"].values)
  np.testing.assert_array_equal(grid.lon, inputs[0]["lon"].values)
  np.testing.assert_array_equal(grid.mask, inputs[0]["glorys_mask"].isel(depth=0).values.astype(bool))
