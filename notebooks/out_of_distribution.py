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
# # Are the years after training out of distribution?
#
# A model trained on 1993 to June 2019 is used on later years. The ocean warms, its surface rises, and the reanalysis
# that describes it changes with its observations: are its inputs in those years still like those it was trained on?
# This depends on how the fields are normalized. This notebook compares, at 1° and at a few depths:
#
# 1. four normalizations: scores per cell or anomalies scaled per level, each with the trend removed or not;
# 2. anomalies against raw fields, under the same scaling per level;
# 3. the resolution of the data at depth, which limits what a normalization can do;
# 4. the variability of the currents, which may change even where their mean does not.
#
# It reads the local copy of ARCO-OCEAN at 1° (`moby-dick download`) and, for section 3, 40 days of salinity at 0.25°:
#
# ```bash
# moby-dick download s3://ogs-arco-ocean/historical/res=0p25 0p25_sample.zarr \
#     --set 'variables=["so", "seafrac"]' --set 'period=["2010-01-01", "2010-02-09"]'
# ```
#
# It takes about an hour, mostly reading, and 36 GB of memory.

# %%
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import concurrent.futures
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mobydick.config import get_data_dir
from mobydick.data.calendar import climatology_index
from mobydick.data.climatology import basis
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
pd.set_option("display.width", 200, "display.max_columns", 30)

dataset = open_store(str(get_data_dir() / "1p0" / "dataset.zarr"), io_threads=16)
time = dataset["time"]
dates = pd.DatetimeIndex(time.values)
depth = dataset["depth"].values
bins = climatology_index(time)
terms = basis(time, np.datetime64("2006-01-01"), 4).values
sea_area = (dataset["areacello"].astype(float) * dataset["seafrac"]).transpose("depth", "lat", "lon").values
TRAIN = np.asarray(dates <= "2019-06-30")
PERIODS = {
  "training": TRAIN,
  "July 2019 to 2023": np.asarray((dates > "2019-06-30") & (dates < "2024-01-01")),
  "2024 to 2026": np.asarray(dates >= "2024-01-01"),
}
LEVELS = [0, 20, 30, 35, 40, 47]
SERIES = [("zos", None), ("2t", None), *((name, level) for name in ("thetao", "so", "uo", "vo") for level in LEVELS)]


def label(name: str, level: int | None) -> str:
  return name if level is None else f"{name}, {depth[level]:,.0f} m"


def read(name: str, level: int | None) -> tuple[np.ndarray, np.ndarray]:
  """The series at the sea cells, (days, cells) in float32, and the relative sea area of the cells."""
  series = dataset[name] if level is None else dataset[name].isel(depth=level)
  area = sea_area[level or 0].ravel()
  sea = area > 0
  blocks = [
    series.isel(time=slice(start, start + 512)).transpose("time", "lat", "lon").values.reshape(-1, area.size)[:, sea]
    for start in range(0, time.size, 512)
  ]
  return np.concatenate(blocks).astype(np.float32), (area[sea] / area[sea].sum())


# %% [markdown]
# ## 1. Four normalizations
#
# Everything is fitted on the training period and applied to the whole record:
#
# - **z-scores**: minus the mean of the day of the year, over the standard deviation of that day, both per cell and
#   over a window of 29 days: the statistics ARCO-OCEAN used to publish;
# - **z-scores, detrended**: the same after removing the linear trend of the cell;
# - **anomalies per level**: minus the mean of the day of the year of the cell, then over one standard deviation for the
#   whole level, as GraphCast scales its fields;
# - **anomalies per level, detrended**: minus the climatology with its trend (`moby-dick compute-climatology`), then
#   over one standard deviation for the level: what moby-dick trains on.
#
# For each: the mean of the inputs, the share beyond 3 and the largest value, and the *shift of the cells*: the mean
# over the cells of |mean of the period| over the standard deviation of the cell's own series. It tells how unusual a
# period is for the cells, whatever the scaling.


# %%
def day_of_year_statistics(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """The mean and standard deviation per day of the year (days, cells) over the training period, in a 29-day window."""
  sums = np.zeros((3, 365, x.shape[1]))
  for day in range(365):
    values = x[TRAIN & (bins == day)].astype(np.float64)
    sums[0, day] = len(values)
    sums[1, day], sums[2, day] = values.sum(axis=0), (values**2).sum(axis=0)
  offsets = np.arange(-14, 15)
  window = np.exp(-0.5 * (offsets / 7) ** 2)
  count, total, squares = (sum(w * np.roll(s, -o, axis=0) for o, w in zip(offsets, window, strict=True)) for s in sums)
  mean = total / count
  return mean.astype(np.float32), np.sqrt(np.maximum(squares / count - mean**2, 0)).astype(np.float32)


def describe(values: np.ndarray, weights: np.ndarray) -> dict:
  """The metrics of a normalized series, per period."""
  own_mean, own_std = values[TRAIN].mean(axis=0), values[TRAIN].std(axis=0)
  usable = own_std > 1e-3 * np.median(own_std)
  result = {}
  for period, days in PERIODS.items():
    v = values[days]
    shift = np.abs(v.mean(axis=0) - own_mean) / np.where(usable, own_std, 1)
    result[period, "mean"] = v.mean(axis=0) @ weights
    result[period, "% beyond 3"] = 100 * (np.abs(v) > 3).mean(axis=0) @ weights
    result[period, "largest"] = np.abs(v).max()
    result[period, "shift of the cells"] = shift[usable] @ weights[usable] / weights[usable].sum()
  return result


def compare(series: tuple[str, int | None]) -> dict:
  x, weights = read(*series)
  coefficients = np.linalg.solve(terms[TRAIN].T @ terms[TRAIN], terms[TRAIN].T @ x[TRAIN].astype(np.float64))
  mean, std = day_of_year_statistics(x)
  floor = std[std > 0].min()
  result = {"z-scores": describe((x - mean[bins]) / np.maximum(std, floor)[bins], weights)}
  anomaly = x - mean[bins]
  level = lambda a: a / np.sqrt((a[TRAIN] ** 2).mean(axis=0) @ weights)
  result["anomalies per level"] = describe(level(anomaly), weights)
  detrended = x - (terms[:, [1]] @ coefficients[[1]]).astype(np.float32)
  mean, std = day_of_year_statistics(detrended)
  floor = std[std > 0].min()
  result["z-scores, detrended"] = describe((detrended - mean[bins]) / np.maximum(std, floor)[bins], weights)
  result["anomalies per level, detrended"] = describe(level((x - terms @ coefficients).astype(np.float32)), weights)
  return {(label(*series), scheme): values for scheme, values in result.items()}


SCHEMES = ["z-scores", "z-scores, detrended", "anomalies per level", "anomalies per level, detrended"]
with concurrent.futures.ThreadPoolExecutor(2) as executor:
  table = pd.DataFrame({k: v for part in executor.map(compare, SERIES) for k, v in part.items()}).T
for metric in ("mean", "% beyond 3", "largest", "shift of the cells"):
  print(
    f"\n{metric}\n",
    table.xs(metric, axis=1, level=1)
    .unstack()
    .reindex(columns=SCHEMES, level=1)
    .map(lambda v: f"{v:.3g}")
    .loc[[label(*s) for s in SERIES]]
    .to_string(),
  )

# %%
after = "July 2019 to 2023"
fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True, layout="constrained")
rows = np.arange(len(SERIES))[::-1]
for ax, metric, title in (
  (axes[0], "mean", "Mean of the inputs (training: 0)"),
  (axes[1], "shift of the cells", "Shift of the cells, in their own standard deviations"),
):
  for scheme, colour in zip((SCHEMES[0], SCHEMES[2], SCHEMES[3]), (ORANGE, AQUA, BLUE), strict=True):
    values = table[after, metric].unstack()[scheme].loc[[label(*s) for s in SERIES]]
    ax.plot(values, rows, "o", color=colour, ms=7, label=scheme)
  ax.axvline(0, color=GREY, lw=1)
  ax.set(title=title, yticks=rows, yticklabels=[label(*s) for s in SERIES])
axes[0].legend(frameon=False)
fig.suptitle(f"Inputs of {after}, normalized on 1993 to June 2019")

# %% [markdown]
# **The trend moves the mean.** Without a trend, the inputs of the sea surface height and of the temperature drift
# away from 0: by 0.65 and 0.44 standard deviations of the level in 2019–2023, 0.86 and 0.70 in 2024–2026 (z-scores:
# up to 1.2). With it, 0.11 and 0.13, then 0.20 and 0.32. The cells shift less as well: 0.34 of their own standard
# deviations instead of 0.87 for the sea surface height, 0.35 instead of 0.57 for the surface temperature. What is
# left is not small in the last years, warmer than a straight line fitted to 2019 predicts.
#
# **Where it does not help.** For the salinity the shift of the cells is about the same with a trend or without, and
# its mean becomes slightly negative (−0.14 at the surface). At 4,833 m a trend makes the cells shift more (1.1
# instead of 0.9 for the temperature), as it extrapolates the change of the early years (`climatology_harmonics.py`).
# For the currents it adds a little noise; here every variable has one, for comparison, while moby-dick's climatology
# has none for them.
#
# **The scale per level tames the tails.** z-scores have 0.2–0.9 % of their values beyond 3 in training, but up to 8 %
# in 2019–2023 and 16 % in 2024–2026 below 2,000 m: where a cell hardly varied during training, a small change is many
# standard deviations, up to 1,430 for the salinity at 4,833 m. Scaled per level, 1.3–2.3 % are beyond 3 in training
# and 1.7–4.1 % after it, and the largest values stay what they were. They are large, however, in training too: up to
# 193 for the surface salinity, in a few cells near rivers and ice. Compressing the inputs by asinh, against these
# tails, was tried at 1° and brought no gain.
#
# ## 2. Anomalies against raw fields
#
# GraphCast normalizes raw fields per variable and level. Under the same scaling the spread of a raw field is mostly
# geography and season: the table compares it with that of the anomalies, and gives the root mean square daily change,
# what the model has to predict, in units of each. The model computes in bfloat16, whose values near 1 are $2^{-8}$ to
# $2^{-7}$ apart (0.004 to 0.008): changes smaller than that are partly lost to rounding in the input.


# %%
def raw_against_anomalies(series: tuple[str, int | None]) -> dict:
  x, weights = read(*series)
  x = x[TRAIN].astype(np.float64)
  coefficients = np.linalg.solve(terms[TRAIN].T @ terms[TRAIN], terms[TRAIN].T @ x)
  anomaly = x - terms[TRAIN] @ coefficients
  mean = x.mean(axis=0) @ weights
  raw = np.sqrt(((x - mean) ** 2).mean(axis=0) @ weights)
  spread = np.sqrt((anomaly**2).mean(axis=0) @ weights)
  raw_change = np.sqrt((np.diff(x, axis=0) ** 2).mean(axis=0) @ weights)
  change = np.sqrt((np.diff(anomaly, axis=0) ** 2).mean(axis=0) @ weights)
  return {
    "raw mean": mean,
    "raw std": raw,
    "anomaly std": spread,
    "raw / anomaly std": raw / spread,
    "daily change / anomaly std": change / spread,
    "daily change / raw std": raw_change / raw,
    "raw / anomaly daily change": raw_change / change,
  }


with concurrent.futures.ThreadPoolExecutor(2) as executor:
  raw_table = pd.DataFrame(list(executor.map(raw_against_anomalies, SERIES)), index=[label(*s) for s in SERIES])
print(raw_table.map(lambda v: f"{v:.3g}").to_string())

# %%
fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
ax.axvspan(2**-8, 2**-7, color="#e6e6e6", label="bfloat16 step near 1")
ax.plot(raw_table["daily change / anomaly std"], rows, "o", color=BLUE, ms=7, label="anomalies")
ax.plot(raw_table["daily change / raw std"], rows, "o", color=ORANGE, ms=7, label="raw fields")
ax.set(
  xscale="log", yticks=rows, yticklabels=raw_table.index, xlabel="rms daily change, in standard deviations of the level"
)
ax.set_title("What the model has to predict, in units of its inputs")
ax.legend(frameon=False)

# %% [markdown]
# The spread of a raw field is 6 to 32 times that of its anomalies for the temperature and the salinity, 9 times for
# the sea surface height and 1.1 to 1.5 times for the currents, whose mean is small. What changes from one day to the
# next is the same in both, so in units of the input it is as many times smaller for raw fields: for the deep
# temperature and salinity it falls to the bfloat16 step or below it.
#
# A model of raw fields therefore has to be trained in float32 as well, to tell a worse representation from rounding.
#
# ## 3. The resolution of deep salinity
#
# GLORYS12 is distributed as packed integers. At 0.25° each cell averages 3 × 3 cells of the original grid, so its
# values move in ninths of the packing step.

# %%
sample_path = get_data_dir() / "0p25_sample.zarr"
if sample_path.exists():
  sample = open_store(str(sample_path), io_threads=16)
  rows_so = {}
  for level in (25, 35, 42, 46):
    full = sample["seafrac"].isel(depth=level).values > 0.999
    values = sample["so"].isel(depth=level).transpose("time", "lat", "lon").values[:, full].astype(np.float64)
    changes = np.diff(values, axis=0)
    rows_so[f"{depth[level]:,.0f} m"] = {
      "daily changes exactly 0, %": 100 * (changes == 0).mean(),
      "smallest change (1st percentile), psu": np.quantile(np.abs(changes[changes != 0]), 0.01),
      "rms change of the level, psu": np.sqrt((changes**2).mean()),
      "rms change of the median cell, psu": np.median(np.sqrt((changes**2).mean(axis=0))),
    }
  print(pd.DataFrame(rows_so).T.map(lambda v: f"{v:.2g}").to_string())
else:
  print(f"{sample_path} not found: see the introduction")

# %% [markdown]
# At 1,062 m 19 % of the daily changes are exactly 0, at 2,866 m 60 % and at 4,405 m 74 %; the smallest change is 1.7
# × 10⁻⁴ psu, the step of the data. The change of the median cell is as large as that step at 2,866 m, and smaller at
# 4,405 m. Scaling each cell by its own daily change would give rounding the weight of a signal; the change of the
# level, 3 to 5 times the step, is set by the cells where the salinity does move.
#
# ## 4. The variability of the currents
#
# The currents have no trend to speak of, but their variability may change: the kinetic energy of the ocean has been
# reported to grow (Hu et al., 2020, *Science Advances*, 6, eaax7727; Martínez-Moreno et al., 2021, *Nature Climate
# Change*, 11, 397–403), and that of a reanalysis can also change with its observations (Bengtsson et al., 2004, *J.
# Geophys. Res.*, 109, D11111). Below, for each year, the root mean square over the sea of the departures from the
# mean and the seasonal cycle of that same year, relative to its mean over the training years, with the wind above it
# for comparison.
#
# The departures from the climatology of the training years would not do: after June 2019 they also contain the error
# of its extrapolation, which looks like a rise of the variability just when training ends (by 3 to 4 % at the
# surface, where there is none).


# %%
def yearly_rms(names: tuple[str, str], level: int | None) -> pd.Series:
  """The root mean square, per year, of the speed of the departures of a vector from the year's mean and seasonal cycle
  (two harmonics)."""
  total = np.zeros(time.size)
  for name in names:
    x, weights = read(name, level)
    for year in range(1993, 2026):
      days = dates.year == year
      cycle, values = terms[days][:, [0, 2, 3, 4, 5]], x[days].astype(np.float64)
      total[days] += (values - cycle @ np.linalg.lstsq(cycle, values, rcond=None)[0]) ** 2 @ weights
  yearly = pd.Series(total, index=dates).groupby(dates.year).mean()
  return np.sqrt(yearly.loc[1993:2025])


def growth(series: pd.Series) -> tuple[float, float]:
  """The trend of the logarithm of a yearly series, in % per decade, and its error with a lag-1 autocorrelation."""
  years = series.index.to_numpy() - series.index.to_numpy().mean()
  values = np.log(series.to_numpy())
  slope = (years * values).sum() / (years**2).sum()
  residuals = values - values.mean() - slope * years
  r1 = float(np.clip((residuals[1:] * residuals[:-1]).sum() / (residuals**2).sum(), 0, 0.9))
  error = np.sqrt((residuals**2).sum() / (len(values) - 2) / (years**2).sum() * (1 + r1) / (1 - r1))
  return 1000 * slope, 1000 * error


speeds = {"wind, 10 m": yearly_rms(("10u", "10v"), None)}
speeds |= {f"currents, {depth[level]:,.0f} m": yearly_rms(("uo", "vo"), level) for level in LEVELS}
fig, axes = plt.subplots(2, 4, figsize=(14, 5.5), sharex=True, sharey=True, layout="constrained")
for ax, (name, series) in zip(axes.flat, speeds.items(), strict=False):
  relative = 100 * (series / series.loc[1993:2018].mean() - 1)
  ax.plot(relative, color=BLUE)
  ax.axhline(0, color=GREY, lw=1)
  ax.axvline(2019.5, color=GREY, lw=1, ls=":")
  slope, error = growth(series)
  ax.set_title(f"{name}\n{slope:+.1f} ± {error:.1f} % per decade", fontsize=10)
  periods = {
    f"{first}-{last}": relative.loc[first:last].mean() for first, last in ((1993, 2003), (2005, 2018), (2020, 2025))
  }
  print(f"{name}: {slope:+.2f} ± {error:.2f} % per decade;", ", ".join(f"{k} {v:+.1f} %" for k, v in periods.items()))
axes.flat[-1].axis("off")
axes[0, 0].set_ylabel("%")
axes[1, 0].set_ylabel("%")
fig.suptitle("Yearly rms of the anomalies, relative to 1993 to 2018 (dotted: the end of training)")

# %% [markdown]
# The currents do not become more variable at the surface, and hardly at 78 m (0.6 % per decade). At 454 m and below
# they do, in steps rather than gradually. In 2004–2005 the variability jumps by 10 to 15 % below 1,000 m, then falls
# back over some ten years: Argo floats enter the assimilation of GLORYS12 in those years, and the bias correction
# changes, so this is likely the reanalysis. Between 2015–2018 and 2020–2025 it rises again, by 3 % at 1,062 m and 5 %
# at 2,225 and 4,833 m, after the forcing of GLORYS12 passed from ERA-Interim to ERA5 in 2019, which is no proof that
# it is the cause. The wind does not change. The trends, 1 to 3 % per decade, are one to two errors.
#
# For a model trained to June 2019, the deep currents of the validation years are thus a few percent more variable
# than the last ones of training, but not more than those of 2005–2010. It is little beside the shift of the mean of
# the deep temperature and salinity (section 1).
#
# ## Summary
#
# - Anomalies with the trend removed, scaled per level, are the inputs closest to those of training: 2 to 4 % beyond 3
#   standard deviations in any year, and most of the drift of the sea level and of the temperature above 2,000 m gone.
# - The ocean below 2,000 m remains out of distribution, by 0.8 to 1.5 standard deviations of the cells, whatever the
#   normalization.
# - Raw fields under the same scaling need float32 to be compared fairly.
# - Scales per cell would amplify the rounding of the deep salinity.
# - The variability of the currents does not change at the surface; below 1,000 m it does by a few percent, with the
#   reanalysis rather than gradually.

# %%
if "ipykernel" not in sys.modules:
  plt.show()
