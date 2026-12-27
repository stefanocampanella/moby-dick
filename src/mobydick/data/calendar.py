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
"""The days of a climatology."""

import numpy as np
import xarray as xr

# Day of year of February 29 (1-based).
_FEB_29 = 60


def climatology_index(time: xr.DataArray) -> np.ndarray:
  """Return the index of each date in a 365-day climatology with time coordinates 0, ..., 364.

  In leap years, February 29 takes the values of February 28 and later days are shifted back by one.
  """
  dayofyear = time.dt.dayofyear.values
  after_feb_28 = time.dt.is_leap_year.values & (dayofyear >= _FEB_29)
  return dayofyear - 1 - after_feb_28
