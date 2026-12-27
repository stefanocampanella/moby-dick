# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The climatology: harmonics, trend and period
#
# The models of moby-dick see anomalies from a climatology fitted at each cell by least squares (`moby-dick
# compute-climatology`):
#
# $$\mathrm{normal}(\tau) = a_0 + b\,\tau + \sum_{k=1}^{K}\left(\alpha_k \cos 2\pi k\tau + \beta_k \sin 2\pi k\tau\right),$$
#
# with $\tau$ the time in years. This notebook documents its choices:
#
# 1. the number of harmonics $K$, by cross-validation;
# 2. how certain the trends are, and which variables get one;
# 3. a trend from 1993, from 2005, or with a change of slope in 2005;
# 4. why the trend is fitted together with the seasonal cycle.
#
# It reads the local copy of ARCO-OCEAN at 1° (`moby-dick download`), at a few levels of the 3D variables. It takes
# about 30 minutes and 12 GB of memory with 8 threads.

# %%
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import concurrent.futures
import dataclasses
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mobydick.config import get_data_dir
from mobydick.data.calendar import climatology_index
from mobydick.data.climatology import DAYS_PER_YEAR, basis
from mobydick.data.source import open_store

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#666666"
plt.rcParams.update(
  {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "lines.linewidth": 2,
  }
)

dataset = open_store(str(get_data_dir() / "1p0" / "dataset.zarr"), io_threads=16)
time = dataset["time"]
TRAIN_END = np.datetime64("2019-06-30")
# Depth positions: about 0.5, 78, 454, 1,062, 2,225 and 4,833 m.
LEVELS = [0, 20, 30, 35, 40, 47]
OCEAN = [("zos", None), *((name, level) for name in ("thetao", "so", "uo", "vo") for level in LEVELS)]
FORCINGS = [(name, None) for name in ("2t", "2d", "10u", "10v", "mslp", "ssrd", "strd")]
print(f"{time.size} days, {str(time.values[0])[:10]} to {str(time.values[-1])[:10]}")

# %% [markdown]
# ## One pass over the data
#
# All fits below are least squares on subsets of days and of terms. They need, for each subset, the sums $X^T X$, $X^T
# x$ and $\sum x^2$, with $X$ the terms at each day (a constant, $\tau$, 10 harmonics, and $\max(\tau - \tau_{2005},
# 0)$ for a change of slope). These sums are taken once per half-year; every fit then adds the halves it uses.
#
# Cells are weighted by sea area; the atmosphere counts above the sea, which it forces.

# %%
HARMONICS = 10
EPOCH = np.datetime64("2006-01-01")
terms = basis(time, EPOCH, HARMONICS).values
years = terms[:, 1]
hinge = np.maximum(years - (np.datetime64("2005-01-01") - EPOCH) / np.timedelta64(1, "D") / DAYS_PER_YEAR, 0.0)
terms = np.column_stack([terms, hinge])
dates = pd.DatetimeIndex(time.values)
halves = (dates.year - 1993) * 2 + (dates.month > 6)
HALVES = np.arange(halves.max() + 1)
TRAIN = HALVES < (2019 - 1993) * 2 + 1  # to 2019-06-30
sea_area = (dataset["areacello"].astype(float) * dataset["seafrac"]).transpose("depth", "lat", "lon").values


@dataclasses.dataclass
class Sums:
  """The sums of a series over each half-year: X'X (halves, terms, terms), X'x (halves, terms, cells), x² (halves, cells),
  and the relative sea area of the cells."""

  xtx: np.ndarray
  xty: np.ndarray
  yty: np.ndarray
  weights: np.ndarray


def read_sums(name: str, level: int | None) -> Sums:
  series = dataset[name] if level is None else dataset[name].isel(depth=level)
  area = sea_area[level or 0].ravel()
  sea = area > 0
  xtx, xty, yty = [], [], []
  for half in HALVES:
    days = np.flatnonzero(halves == half)
    values = series.isel(time=slice(days[0], days[-1] + 1)).transpose("time", "lat", "lon").values
    values = values.reshape(days.size, -1)[:, sea].astype(np.float64)
    x = terms[days]
    xtx.append(x.T @ x)
    xty.append(x.T @ values)
    yty.append((values**2).sum(axis=0))
  return Sums(np.stack(xtx), np.stack(xty), np.stack(yty), area[sea] / area[sea].sum())


# Columns of the terms: a fit with K harmonics, with a trend or without, with a change of slope or without.
def columns(harmonics: int, trend: bool = True, change: bool = False) -> list[int]:
  return [0, *([1] if trend else []), *range(2, 2 + 2 * harmonics), *([terms.shape[1] - 1] if change else [])]


def fit(sums: Sums, chosen: np.ndarray, cols: list[int]) -> np.ndarray:
  """The coefficients (terms used, cells) fitted on the half-years chosen."""
  xtx = sums.xtx[chosen].sum(axis=0)[np.ix_(cols, cols)]
  return np.linalg.solve(xtx, sums.xty[chosen].sum(axis=0)[cols])


def squared_error(sums: Sums, chosen: np.ndarray, cols: list[int], coefficients: np.ndarray) -> np.ndarray:
  """The sum of squared errors of a fit over the half-years chosen, per cell."""
  xtx, xty = sums.xtx[chosen].sum(axis=0)[np.ix_(cols, cols)], sums.xty[chosen].sum(axis=0)[cols]
  return sums.yty[chosen].sum(axis=0) + (coefficients * (xtx @ coefficients - 2 * xty)).sum(axis=0)


# %% [markdown]
# ## 1. The number of harmonics
#
# Each calendar year of the training period is withheld in turn, the climatology is fitted on the others, and its
# squared error over the withheld year is summed. Too few harmonics miss part of the seasonal cycle; too many fit the
# weather of the years used. The table gives the excess of the root mean square error over that of the best $K$, in
# percent, with a trend; the last column is a fit with $K = 4$ and no trend.

# %%
KS = [1, 2, 3, 4, 5, 6, 8, 10]


def cross_validate(sums: Sums) -> dict:
  errors = dict.fromkeys([*KS, "no trend"], 0.0)
  for year in range(1993, 2019):
    held = np.isin(HALVES, [2 * (year - 1993), 2 * (year - 1993) + 1])
    for key in errors:
      cols = columns(4, trend=False) if key == "no trend" else columns(key)
      coefficients = fit(sums, TRAIN & ~held, cols)
      errors[key] += squared_error(sums, held, cols, coefficients) @ sums.weights
  best = min(errors[k] for k in KS)
  return {f"K={key}" if key in KS else key: 100 * (np.sqrt(value / best) - 1) for key, value in errors.items()}


# %% [markdown]
# ## 2. The trends and their errors
#
# Ordinary least squares gives the trend $b$ without bias even though the residuals are correlated in time, but its
# textbook error, which counts every day as an independent observation, is far too small. The error used here takes
# two steps:
#
# 1. the residuals are averaged by calendar year, and the error is that of a trend of these $n = 26$ values,
#    $s / \sqrt{\sum (t_y - \bar t)^2}$, with $s$ their standard deviation;
# 2. what correlation remains between years is accounted for by an effective sample size, $n (1 - r_1) / (1 + r_1)$
#    for a first-order autoregressive process with lag-1 correlation $r_1$ (Santer et al., 2000, *J. Geophys. Res.*,
#    105, 7337), which multiplies the error by $\sqrt{(1 + r_1)/(1 - r_1)}$.
#
# With so few years $r_1$ is itself uncertain (about ±0.2) and tends to be underestimated: the errors are indicative.
# They serve to choose which variables get a trend; the climatology does not need them.


# %%
def trend_statistics(sums: Sums) -> dict:
  cols = columns(4)
  coefficients = fit(sums, TRAIN, cols)
  slope = coefficients[1]
  whole_years = 26
  days = np.array([sums.xtx[2 * y : 2 * y + 2, 0, 0].sum() for y in range(whole_years)])
  means = np.array([sums.xty[2 * y : 2 * y + 2, 0].sum(axis=0) for y in range(whole_years)])
  normals = np.array([sums.xtx[2 * y : 2 * y + 2, 0].sum(axis=0)[cols] @ coefficients for y in range(whole_years)])
  residuals = (means - normals) / days[:, None]
  s2 = (residuals**2).sum(axis=0) / (whole_years - 2)
  # Some coastal cells have a velocity of 0 on all days.
  squares = (residuals**2).sum(axis=0)
  r1 = np.clip((residuals[1:] * residuals[:-1]).sum(axis=0) / np.where(squares > 0, squares, np.inf), 0.0, 0.9)
  year_times = np.arange(whole_years) - (whole_years - 1) / 2
  error = np.sqrt(s2 / (year_times**2).sum() * (1 + r1) / (1 - r1))
  n_days = sums.xtx[TRAIN, 0, 0].sum()
  inverse = np.linalg.inv(sums.xtx[TRAIN].sum(axis=0)[np.ix_(cols, cols)])[1, 1]
  naive = np.sqrt(squared_error(sums, TRAIN, cols, coefficients) / (n_days - len(cols)) * inverse)
  w = sums.weights
  return {
    "trend per decade": 10 * slope @ w,
    "its error, median": 10 * np.median(error[error > 0]),
    "cells with |trend| > 2 errors, %": 100 * (np.abs(slope) > 2 * error) @ w,
    "textbook / corrected error": np.median((naive / np.where(error > 0, error, np.nan))[error > 0]),
    "lag-1 correlation, median": np.median(r1),
  }


# %% [markdown]
# ## 3. Out of sample
#
# The climatology is fitted to 30 June 2019 and extrapolated. For the 4.5 years after it, the table gives the mean
# over the cells of the absolute mean anomaly, in units of the interannual standard deviation of the cell (that of the
# yearly residuals of section 2). A climatology that keeps up with the data gives about 0.5: the mean of 4.5 years of
# noise is not
# 0. Four climatologies are compared: without a trend, with a trend from 1993, with one fitted from 2005 on, and with a
# change of slope in 2005, when the assimilation of GLORYS12 changed (Argo floats from 2004, a shorter bias correction
# window; Lellouche et al., 2021, *Frontiers in Earth Science*, 9, 698876).


# %%
def out_of_sample(sums: Sums) -> dict:
  after = (HALVES > np.flatnonzero(TRAIN)[-1]) & (HALVES < (2024 - 1993) * 2)
  cols = columns(4)
  coefficients = fit(sums, TRAIN, cols)
  days = np.array([sums.xtx[2 * y : 2 * y + 2, 0, 0].sum() for y in range(26)])
  residuals = np.array(
    [
      (sums.xty[2 * y : 2 * y + 2, 0] - sums.xtx[2 * y : 2 * y + 2, 0][:, cols] @ coefficients).sum(axis=0)
      for y in range(26)
    ]
  )
  spread = np.sqrt(((residuals / days[:, None]) ** 2).sum(axis=0) / 24)
  # Cells that hardly vary from year to year, a few of deep salinity, would dominate the mean.
  usable = spread > 1e-3 * np.median(spread)
  weights = np.where(usable, sums.weights, 0.0) / sums.weights[usable].sum()
  since_2005 = TRAIN & (HALVES >= (2005 - 1993) * 2)
  options = {
    "none": (TRAIN, columns(4, trend=False)),
    "from 1993": (TRAIN, columns(4)),
    "from 2005": (since_2005, columns(4)),
    "change in 2005": (TRAIN, columns(4, change=True)),
  }
  result = {}
  for label, (chosen, used) in options.items():
    c = fit(sums, chosen, used)
    n = sums.xtx[after, 0, 0].sum()
    bias = (sums.xty[after, 0].sum(axis=0) - sums.xtx[after, 0].sum(axis=0)[used] @ c) / n
    result[label] = np.abs(bias) / np.where(usable, spread, 1.0) @ weights
  return result


# %% [markdown]
# ## Results


# %%
def analyse(series: tuple[str, int | None]) -> tuple[dict, dict, dict]:
  sums = read_sums(*series)
  return cross_validate(sums), trend_statistics(sums), out_of_sample(sums)


all_series = [*OCEAN, *FORCINGS]
with concurrent.futures.ThreadPoolExecutor(8) as executor:
  results = list(executor.map(analyse, all_series))
depth = dataset["depth"].values
labels = [name if level is None else f"{name}, {depth[level]:,.0f} m" for name, level in all_series]
validation, trends, outside = (pd.DataFrame([r[i] for r in results], index=labels) for i in range(3))
pd.set_option("display.width", 200, "display.max_columns", 20)
print("Excess of the cross-validated rms error over the best K, %\n", validation.round(2).to_string(), "\n")
print("Trends, 1993 to June 2019\n", trends.map(lambda v: f"{v:.2g}").to_string(), "\n")
print("Mean |bias| over July 2019 to 2023, in interannual standard deviations\n", outside.round(2).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", sharey=True)
shown = {
  "Ocean": (axes[0], ["zos", f"thetao, {depth[0]:,.0f} m", f"so, {depth[40]:,.0f} m", f"uo, {depth[0]:,.0f} m"]),
  "Forcings": (axes[1], ["2t", "2d", "ssrd", "mslp"]),
}
for title, (ax, names) in shown.items():
  for label, colour in zip(names, (BLUE, ORANGE, AQUA, YELLOW), strict=True):
    ax.plot(KS, validation.loc[label, [f"K={k}" for k in KS]], "o-", color=colour, ms=6, label=label)
  ax.axvline(4, color=GREY, lw=1, ls=":")
  ax.set(title=title, xlabel="harmonics K", xticks=KS, ylim=(-0.1, 3))
  ax.legend(frameon=False)
axes[0].set_ylabel("rms error over the best, %")
fig.suptitle("Cross-validated error of the climatology (dotted: the choice, K = 4)")

# %% [markdown]
# **Harmonics.** $K = 4$ is within 0.5 % of the best error for every variable and level, and the best for the surface
# temperature and the air temperature, humidity and longwave radiation. The surface needs at least 3: with $K = 1$ the
# error of the surface temperature is 12 % larger, with $K = 2$ 0.8 %. Deep in the ocean one or two harmonics are
# enough, and the others fit noise, at a cost of 0.2–0.5 %. One $K$ for all is simpler, and the price is small.
#
# **Trends.** Without a trend the withheld years are predicted worse for the sea surface height (by 4 %), the
# temperature (0.7–9 %) and the salinity (2.5–9 %), most of all below 2,000 m, where little else varies. For the
# velocities a trend changes nothing, or makes the surface slightly worse (by 0.3 %): they have none in moby-dick's
# climatology, and their trends exceed two errors in only 8–14 % of the cells, not much more than the 5 % expected by
# chance. For the winds, the pressure and the shortwave radiation the trend is neutral; they keep it so that all
# forcings are treated alike.
#
# The textbook error of a trend is 5 to 30 times too small in the ocean: consecutive days are far from independent.

# %%
fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
rows = np.arange(len(labels))[::-1]
for offset, (label, colour) in enumerate(zip(outside.columns, (GREY, BLUE, ORANGE, AQUA), strict=True)):
  ax.plot(outside[label], rows + 0.15 * (1.5 - offset), "o", color=colour, ms=6, label=label)
ax.set(yticks=rows, yticklabels=labels, xlim=(0, None), xlabel="mean |bias|, in interannual standard deviations")
ax.set_title("Climatologies fitted to June 2019, over July 2019 to 2023")
ax.legend(title="trend", frameon=False, loc="lower right")

# %% [markdown]
# A trend from 1993 brings the bias of the 4.5 years after the fit from 2.0 to 0.7 interannual standard deviations for
# the sea surface height, from 1.1 to 0.7 for the temperature of the upper ocean, and from 1.1 to 0.6 for the air
# temperature. For the salinity of the upper 1,000 m it makes no difference, and for the velocities it makes the bias
# worse (0.57 to 0.64 at the surface), as an extrapolated trend that is not there adds an error.
#
# Starting in 2005, or letting the slope change then, is worse than a single trend for every surface variable: with
# fewer years, the slope is less certain. It helps only near the bottom (0.9 instead of 1.3 for the temperature at
# 4,833 m), where the trend did change. A single trend from 1993 is the choice for all; the deep ocean keeps a bias of
# about one interannual standard deviation after the fit.
#
# ## 4. Fitting the trend and the seasonal cycle together
#
# The usual daily climatology averages each day of the year over the period, with a window of days. If the series has
# a trend and the period does not end on 31 December, the first half of the year has one more year of data than the
# second, and the climatology drops from one half to the other by part of the trend: the anomalies then jump every 1
# July. They jump every 1 January too, as the average keeps the trend within the year only in part. Below, the mean
# over the globe of the sea surface height anomalies, averaged by day of the year over the training period, for both
# climatologies.

# %%
training = dataset["zos"].sel(time=slice(None, TRAIN_END))
sea = sea_area[0].ravel() > 0
values = training.transpose("time", "lat", "lon").values.reshape(training.sizes["time"], -1)[:, sea].astype(np.float64)
mean_height = values @ (sea_area[0].ravel()[sea] / sea_area[0].ravel()[sea].sum())
days_of_year = climatology_index(training["time"])
offsets = np.arange(-14, 15)
window = np.exp(-0.5 * (offsets / 7) ** 2)
counts, totals = np.bincount(days_of_year, minlength=365), np.bincount(days_of_year, mean_height, minlength=365)
smooth = lambda v: sum(w * np.roll(v, -o) for o, w in zip(offsets, window, strict=True))
binned = (smooth(totals.astype(float)) / smooth(counts.astype(float)))[days_of_year]
x = basis(training["time"], EPOCH, 4).values
fitted = x @ np.linalg.lstsq(x, mean_height, rcond=None)[0]
recent = pd.DatetimeIndex(training["time"].values).year >= 2010

fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, layout="constrained")
for ax, normal, colour, title in (
  (axes[0], binned, ORANGE, "Mean of each day of the year, 29-day window"),
  (axes[1], fitted, BLUE, "Trend and 4 harmonics, fitted together"),
):
  ax.plot(training["time"].values[recent], 100 * (mean_height - normal)[recent], color=colour, lw=1.5)
  ax.axhline(0, color=GREY, lw=1)
  ax.set(title=title, ylabel="cm")
fig.suptitle("Global mean anomaly of the sea surface height, fitted on 1993 to June 2019")
for label, normal in (("day-of-year means", binned), ("fit", fitted)):
  anomaly = pd.Series(mean_height - normal, index=pd.DatetimeIndex(training["time"].values))
  for month in (1, 7):
    starts = [pd.Timestamp(y, month, 1) for y in range(1994, 2019)]
    jumps = [
      anomaly[s : s + pd.Timedelta(days=13)].mean()
      - anomaly[s - pd.Timedelta(days=14) : s - pd.Timedelta(days=1)].mean()
      for s in starts
    ]
    print(f"{label}: mean change of the anomaly across 1 {starts[0]:%B}: {1000 * np.mean(jumps):+.2f} mm")

# %% [markdown]
# With the mean of each day of the year, the anomaly steps up by 0.8 mm every 1 January and by 0.9 mm every 1 July,
# two thirds of the 2.7 mm that the sea rises in a year, and the anomalies drift by 4 cm over the period. Fitted
# together, the steps are below 0.05 mm and what is left are the variations between years. (The step of 2 mm in May
# 2019 is in the data.)
#
# ## Summary
#
# - Four harmonics for all variables: within 0.5 % of the best choice for each.
# - A linear trend for all variables but the velocities, for which it makes the years after the fit worse;
#   precipitation has its own statistics (`zero_inflated_anomalies.py`).
# - One trend from 1993, without a change of slope in 2005, which helps only near the bottom.
# - The trend is fitted together with the seasonal cycle, which removes the steps at the turn of the year.
# - The period fitted is that of training, 1993 to June 2019: the years that evaluate a model do not enter its
#   normalization.

# %%
if "ipykernel" not in sys.modules:
  plt.show()
