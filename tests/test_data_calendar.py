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
"""Tests of the days of a climatology (mobydick.data.calendar)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from mobydick.data.calendar import climatology_index


def _climatology_index(dates) -> np.ndarray:
  return climatology_index(xr.DataArray(pd.to_datetime(dates), dims="time"))


@pytest.mark.parametrize(
  ("date", "expected"),
  [
    ("2019-01-01", 0),
    ("2019-02-27", 57),
    ("2019-02-28", 58),
    ("2019-03-01", 59),
    ("2019-12-31", 364),
    ("2020-01-01", 0),
    ("2020-02-27", 57),
    ("2020-02-28", 58),
    ("2020-02-29", 58),
    ("2020-03-01", 59),
    ("2020-12-31", 364),
  ],
)
def test_climatology_index(date, expected):
  """Day of the 365-day climatology: Feb 29 reuses Feb 28, later leap-year days shift back."""
  assert _climatology_index([date]).tolist() == [expected]


@pytest.mark.parametrize("year", [2019, 2020, 2000, 2100])
def test_climatology_index_covers_the_climatology(year):
  """Every year maps onto all 365 days, in order."""
  index = _climatology_index(pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"))
  np.testing.assert_array_equal(np.unique(index), np.arange(365))
  assert np.all(np.diff(index) >= 0)
