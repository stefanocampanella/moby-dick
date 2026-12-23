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
# # Anomalies of precipitation and solar radiation
#
# The atmospheric variables force the ocean, and moby-dick's models see most of them as anomalies: the field minus the
# seasonal cycle and trend of each cell (`moby-dick compute-climatology`), divided by one standard deviation per
# variable (`moby-dick compute-scales`). Two variables need more thought:
#
# - **total precipitation** (`tp`) is zero, or nearly, on most days over much of the globe, and the amount on rainy
#   days is strongly skewed;
# - **downward shortwave radiation** (`ssrd`) is zero in the polar night, and bounded by the sunlight at the top of the
#   atmosphere.
#
# This notebook documents how the two are encoded, and checks the result:
#
# 1. which atmospheric variables are far from a Gaussian anomaly;
# 2. the encodings, and a rejected one;
# 3. cells where it almost never rains;
# 4. time series and maps;
# 5. distributions, in the years fitted and after them;
# 6. stationarity.
#
# It reads the local copy of ARCO-OCEAN at 1° and its climatology. It takes about 20 minutes and 64 GB of
# memory.
#
# **Credits.** Contains modified Copernicus Climate Change Service information 2026
# ([10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47)). Neither the European Commission nor ECMWF is
# responsible for any use that may be made of the Copernicus information or data it contains.

# %%
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy import special, stats
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from mobydick.config import get_data_dir
from mobydick.data import climatology, windows
from mobydick.data.calendar import climatology_index
from mobydick.data.config import PrecipitationConfig, ToaConfig
from mobydick.data.source import open_store

# KPSS tabulates p-values only between 0.01 and 0.1 and warns outside that range: the printed bound is enough.
warnings.simplefilter("ignore", InterpolationWarning)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e6e6"})

directory = get_data_dir() / "1p0"
dataset = open_store(str(directory / "dataset.zarr"), io_threads=16)
normals = open_store(str(directory / "climatology.zarr"), io_threads=16).load()
dates = pd.DatetimeIndex(dataset["time"].values)
lat, lon = dataset["lat"].values, dataset["lon"].values
TRAIN = dates <= pd.Timestamp("2019-06-30")  # the days fitted by the climatology
day_of_year = climatology_index(dataset["time"])
area = np.cos(np.deg2rad(lat.astype(float))).clip(0)
area = np.repeat(area, lon.size) / area.sum() / lon.size  # weights of the flattened cells, summing to 1
print(f"{len(dates)} days from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}, {lat.size} × {lon.size} cells")

# %% [markdown]
# ## 1. Which variables are far from a Gaussian anomaly?
#
# A first look at all the atmospheric variables, on every sixth day of the years fitted (1993 to June 2019). For each:
# the share of days at exactly 0; the skewness and the tails of the anomalies divided by their global standard
# deviation; and the share of cells whose own series has a skewness beyond ±1. `tp` is treated as the other variables
# here, with a mean seasonal cycle, to show why it is not.

# %%
sample = np.flatnonzero(TRAIN)[::6]
EPOCH = np.datetime64(normals.attrs["epoch"])


def weighted_moments(values):
  """Mean, standard deviation and skewness of (days, cells) values, cells weighted by area."""
  mean = values.mean(axis=0) @ area
  variance = ((values - mean) ** 2).mean(axis=0) @ area
  return mean, np.sqrt(variance), ((values - mean) ** 3).mean(axis=0) @ area / variance**1.5


rows = {}
for name in ("2t", "2d", "mslp", "10u", "10v", "strd", "ssrd", "tp"):
  values = dataset[name].isel(time=sample)
  if name == "tp":
    terms = climatology.basis(values["time"], EPOCH, harmonics=4)
    values = values.load()
    normal = terms.values @ climatology.fit(values, terms.values, trend=False).reshape(terms.shape[1], -1)
  else:
    normal = climatology.evaluate(normals, name, values["time"]).values.reshape(sample.size, -1)
  values = values.values.reshape(sample.size, -1)
  anomalies = values - normal
  _, scale, skewness = weighted_moments(anomalies)
  z = np.abs(anomalies / scale)
  rows[name] = {
    "days at exactly 0": (values == 0).mean(axis=0) @ area,
    "skewness": skewness,
    "P(|z| > 3)": (z > 3).mean(axis=0) @ area,
    "P(|z| > 5)": (z > 5).mean(axis=0) @ area,
    "largest |z|": z.max(),
    "cells with |skewness| > 1": (np.abs(stats.skew(anomalies, axis=0)) > 1) @ area,
  }
rows["N(0, 1)"] = {"skewness": 0, "P(|z| > 3)": 2 * stats.norm.sf(3), "P(|z| > 5)": 2 * stats.norm.sf(5)}
print(pd.DataFrame(rows).T.round(4).to_string())

# %% [markdown]
# Every variable has longer tails than a normal distribution once a single scale is used for the globe, because some
# regions vary more than others: 1–2.4 % of the values are beyond 3 standard deviations, against 0.3 %. But only in a
# few places is the anomaly itself skewed (2–11 % of the area for the temperatures, winds, pressure and longwave
# radiation).
#
# Two variables differ. Precipitation is skewed almost everywhere, with values up to 62 standard deviations. Shortwave
# radiation is skewed to the negative side over half of the globe: a clear sky caps it, while clouds can take most of
# it away.

# %% [markdown]
# ## 2. The encodings
#
# **Precipitation: occurrence and amount.** Precipitation is described by two numbers per day, in the spirit of the
# two-part (hurdle) models of daily precipitation (e.g. Wilks, 2011, *Statistical Methods in the Atmospheric Sciences*,
# 3rd edition, chapter 4): whether it rained (at least $\theta$ = 1 mm), and how much if it did.
#
# - **Occurrence anomaly** (`tp_wet` in the training store), $\mathbb{1}\{tp \ge \theta\} - p$, with $p$ the
#   probability of a wet day at that cell and day of the year. It lies in $[-1, 1]$: $1 - p$ on a wet day, $-p$ on a
#   dry one. Divided by $\sqrt{p(1-p)}$ it would have a variance of 1 everywhere, but also values of 10 for a wet day
#   of probability 0.01.
# - **Log anomaly** (`tp`), $\ln(tp/\theta) - m$ on wet days and 0 on dry ones, with $m$ the mean logarithm on the wet
#   days of that cell and time of the year. $\exp$ of it is the ratio of the amount to its usual (geometric) mean: 2
#   mm where 1 mm is usual and 20 mm where 10 mm is usual count the same.
#
# $p$ and $m$ are smoothed over the days of the year by a Gaussian window (29 days, scale 7). Neither has a trend.
#
# **The rejected alternative: a Gamma score.** The amount above 1 mm can be given a Gamma distribution with the mean
# and standard deviation of the wet days of that time of the year, and its probability turned into a normal score, as
# in the standardized precipitation index (McKee, Doesken and Kleist, 1993, 8th Conference on Applied Climatology). It
# needs a standard deviation per cell and day of the year, which in dry places rests on a handful of wet days. Section
# 5 compares the two.
#
# **Shortwave radiation: an anomaly like the others.** Its anomaly is divided by one standard deviation for the globe,
# 40 W m⁻², and the polar night needs no special rule. The radiation there is 0, while the four harmonics, which
# cannot follow a cycle that is flat for months, leave a normal of a few W m⁻²: an anomaly of 0.07 standard deviations
# on average (root mean square) and 0.3 at most, a function of the place and the date only. (Divided by the standard
# deviation of each cell and day of the year, as in earlier versions, the numerical noise of the night had a variance
# of 1.)
#
# **Solar radiation at the top of the atmosphere** (TOA) is given to the models beside `ssrd`. It depends on the
# latitude and the date only. The ratio of the two, the **clearness index**, is the share of the sunlight that reaches
# the surface: about 0.75 under a clear sky, less under clouds.

# %%
THRESHOLD = 1e-3  # m: a wet day has at least 1 mm
rain = PrecipitationConfig.model_validate(
  {"variable": "tp", "threshold": THRESHOLD, "window": 29, "window_scale": 7.0, "prior_days": 2.0}
)
wet_probability = normals["tp_wet_probability"].values.reshape(365, -1)
log_mean = normals["tp_log_mean"].values.reshape(365, -1)
precipitation = dataset["tp"].load()
tp = precipitation.values.reshape(dates.size, -1)
wet = tp >= THRESHOLD
occurrence = wet - wet_probability[day_of_year]
log_amount = np.log(np.maximum(tp, THRESHOLD) / THRESHOLD)
amount = np.where(wet, log_amount - log_mean[day_of_year], np.float32(0))

print(
  f"probability of a wet day: below 0.01 in {(wet_probability < 0.01).mean(axis=0) @ area:.1%} of the area and year"
)
print(f"dry days: {(~wet).mean(axis=0) @ area:.1%}; without any precipitation: {(tp == 0).mean(axis=0) @ area:.1%}")

# %% [markdown]
# ## 3. Cells where it almost never rains
#
# A mean over one wet day is not a climatology. The mean $m$ is therefore shrunk: towards the mean over all wet days of
# the cell, and that towards the global one, as if $\kappa$ wet days with that mean had been observed as well:
#
# $$m = \frac{S + \kappa\, m_\mathrm{year}}{W + \kappa}, \qquad
# m_\mathrm{year} = \frac{S_\mathrm{year} + \kappa\, m_\mathrm{globe}}{W_\mathrm{year} + \kappa},$$
#
# with $W$ the wet days in the window (weighted) and $S$ the sum of their logarithms. The test: fit up to June 2019 with
# several $\kappa$, and compare the errors on the wet days after it, by the number of wet days in the window.

# %%
later = precipitation.isel(time=~TRAIN)
later_wet, later_log = wet[~TRAIN], log_amount[~TRAIN]
train_days = precipitation.isel(time=TRAIN)

# The (weighted) number of wet days in the window of each day of the year.
offsets = np.arange(-14, 15)
window = np.exp(-0.5 * (offsets / 7.0) ** 2)
counts = np.stack([wet[TRAIN & (day_of_year == day)].sum(axis=0) for day in range(365)])
in_window = sum(w * np.roll(counts, -offset, axis=0) for offset, w in zip(offsets, window, strict=True))
never, few = (counts.sum(axis=0) == 0).sum(), (counts.sum(axis=0) < 5).sum()
print(f"Cells without a wet day in the years fitted: {never}; with fewer than 5: {few}")

bins = pd.cut(
  in_window[day_of_year[~TRAIN]][later_wet], [-1, 0, 1, 5, 20, np.inf], labels=["0", "≤ 1", "1–5", "5–20", "> 20"]
)
errors = {}
for prior_days in (0.1, 0.5, 2.0, 10.0):
  settings = rain.model_copy(update={"prior_days": prior_days})
  _, mean = climatology.fit_precipitation(train_days, settings)
  difference = (later_log - mean.reshape(365, -1)[day_of_year[~TRAIN]])[later_wet].astype(float)
  groups = pd.Series(difference**2).groupby(bins, observed=False).mean() ** 0.5
  errors[f"κ = {prior_days:g}"] = {**groups, "all": np.sqrt((difference**2).mean())}
shares = pd.Series(bins).value_counts(normalize=True, sort=False)
print("RMS error of the log amount after June 2019, by the number of wet days in the window")
print(
  pd.DataFrame({**errors, "share of wet days": {**shares, "all": 1.0}}).T.to_string(
    float_format=lambda value: f"{value:.3g}"
  )
)

# %% [markdown]
# $\kappa = 2$ gives the smallest errors where the window holds 1 to 20 wet days, and costs 2–4 % where it holds
# fewer, which happens on 1 wet day in 10,000. A $\kappa$ of 10 trusts the yearly mean too much. Where it rains often,
# 99.5 % of the wet days, the choice makes no difference. The point of the prior is less the average error than that
# the mean is defined everywhere, also at the 27 cells where no wet day was seen in the years fitted.

# %% [markdown]
# ## 4. Time series and maps
#
# **Precipitation in 2023** at five places: the daily amount (top; the dashed line is 1 mm), and below it the occurrence
# anomaly (orange) and, on wet days, the log anomaly (blue).

# %%
rain_points = {  # name: (latitude °N, longitude °E)
  "West Pacific warm pool (0°N, 150°E)": (0, 150),
  "Central equatorial Pacific (0°N, 170°W)": (0, 190),
  "Bay of Bengal (15°N, 88°E)": (15, 88),
  "Derna, Libya (33°N, 23°E)": (33, 23),
  "North Atlantic (50°N, 30°W)": (50, 330),
}
sun_points = {"Central Arctic (85°N, 150°E)": (85, 150), "Sahel (17°N, 35°E)": (17, 35)}
cells = {name: (north + 90) * lon.size + east for name, (north, east) in (rain_points | sun_points).items()}
year = np.flatnonzero(dates.year == 2023)

figure, axes = plt.subplots(10, 1, figsize=(12, 16), sharex=True, layout="constrained", height_ratios=[1, 1.3] * 5)
for row, name in enumerate(rain_points):
  top, bottom = axes[2 * row], axes[2 * row + 1]
  days = dates[year]
  top.bar(days, 1000 * tp[year, cells[name]], width=1, color=BLUE)
  top.axhline(1, color=GREY, lw=0.8, ls="--")
  top.set(title=name, ylabel="mm")
  rainy = wet[year, cells[name]]
  bottom.axhline(0, color=GREY, lw=0.5)
  bottom.plot(
    days, occurrence[year, cells[name]], color=ORANGE, lw=1, drawstyle="steps-mid", label="occurrence anomaly"
  )
  bottom.plot(days[rainy], amount[year, cells[name]][rainy], "o", color=BLUE, ms=3.5, label="log anomaly")
  bottom.set(ylim=(-3.5, 4.5))
axes[1].legend(fontsize="small", loc="upper left", ncols=2)
plt.show()

# %% [markdown]
# **Shortwave radiation in 2023** at three places: the daily mean at the surface and at the top of the atmosphere (top),
# and the anomaly of `ssrd` over its standard deviation over the globe (bottom).

# %%
SECONDS = 86400.0
toa_settings = ToaConfig(name="toa", scale=SECONDS)  # the daily mean, W m-2
ssrd = dataset["ssrd"].load()
radiation_anomaly = np.empty((dates.size, area.size), np.float32)
for start in range(0, dates.size, 366):
  block = slice(start, start + 366)
  values = ssrd.isel(time=block)
  normal = climatology.evaluate(normals, "ssrd", values["time"]).values
  radiation_anomaly[block] = (values.values - normal).reshape(len(values), -1)
ssrd_scale = np.sqrt((radiation_anomaly[TRAIN].astype(float) ** 2).mean(axis=0) @ area)
radiation_anomaly /= ssrd_scale
print(f"standard deviation of the anomalies of ssrd: {ssrd_scale / SECONDS:.1f} W m-2")

toa = windows.toa_incident_solar_radiation(dates[year].values, lat, lon, toa_settings).reshape(year.size, -1)
names = [*sun_points, "North Atlantic (50°N, 30°W)"]
figure, axes = plt.subplots(6, 1, figsize=(12, 10), sharex=True, layout="constrained", height_ratios=[1, 1.3] * 3)
for row, name in enumerate(names):
  top, bottom = axes[2 * row], axes[2 * row + 1]
  surface = ssrd.values[year].reshape(year.size, -1)[:, cells[name]] / SECONDS
  top.plot(dates[year], toa[:, cells[name]], color=GREY, lw=1.2, label="top of the atmosphere")
  top.plot(dates[year], surface, color=BLUE, lw=1, label="surface (ssrd)")
  top.set(title=name, ylabel="W m$^{-2}$")
  bottom.axhline(0, color=GREY, lw=0.5)
  bottom.plot(dates[year], radiation_anomaly[year, cells[name]], color=BLUE, lw=1)
  bottom.set(ylabel="anomaly / std", ylim=(-6, 4))
axes[0].legend(fontsize="small", loc="upper left", ncols=2)
plt.show()

# %% [markdown]
# **Maps of 10 September 2023,** the day the rain of Storm Daniel broke the dams above Derna.

# %%
map_day = dates.get_loc(pd.Timestamp("2023-09-10"))
sea = dataset["seafrac"].isel(depth=0).values


def draw(axis, values, title, label, **options):
  """A map with the coastline (the edge of the sea of the 1° grid)."""
  mesh = axis.pcolormesh(lon, lat, np.reshape(values, (lat.size, lon.size)), rasterized=True, **options)
  axis.contour(lon, lat, sea, levels=[0.5], colors="black", linewidths=0.4)
  axis.set(title=title, aspect="equal", facecolor="0.85", xticks=[], yticks=[])
  axis.figure.colorbar(mesh, ax=axis, shrink=0.7, label=label)


sunlight = toa[map_day - year[0]]
clearness = np.where(sunlight > 10, ssrd.values[map_day].ravel() / SECONDS / np.maximum(sunlight, 1), np.nan)
figure, axes = plt.subplots(3, 2, figsize=(16, 11), layout="constrained")
millimetres = 1000 * tp[map_day]
shown = np.where(millimetres >= 0.1, millimetres, np.nan)
draw(axes[0, 0], shown, "Precipitation", "mm (grey: below 0.1)", cmap="Blues", norm=LogNorm(0.1, 100))
draw(axes[1, 0], occurrence[map_day], "Occurrence anomaly", "indicator − probability", cmap="BrBG", vmin=-1, vmax=1)
logs = np.where(wet[map_day], amount[map_day], np.nan)
draw(axes[2, 0], logs, "Log anomaly on wet days", "ln ratio (grey: dry)", cmap="BrBG", vmin=-3, vmax=3)
draw(axes[0, 1], sunlight, "Top of the atmosphere", "W m$^{-2}$", cmap="Greys_r", vmin=0, vmax=450)
draw(axes[1, 1], clearness, "Clearness index", "ssrd / TOA (grey: night)", cmap="Blues_r", vmin=0, vmax=0.85)
draw(axes[2, 1], radiation_anomaly[map_day], "Anomaly of ssrd", "over the global std", cmap="PuOr_r", vmin=-3, vmax=3)
plt.show()

# %% [markdown]
# ## 5. Distributions, in the years fitted and after them
#
# What the models see is each encoding divided by one standard deviation (`compute-scales`). The table gives its moments
# and tails over the years fitted and over the seven years after them. The Gamma score, already a normal score, is
# computed from the mean and standard deviation of the wet days in the same windows, without the shrinkage, which it has
# no counterpart of.

# %%
amounts = np.where(wet, tp - THRESHOLD, 0).astype(np.float32)


def windowed(values):
  """Sums over the window of each day of the year of (days, cells) values of the years fitted."""
  sums = np.stack([values[TRAIN & (day_of_year == day)].sum(axis=0, dtype=float) for day in range(365)])
  return sum(w * np.roll(sums, -offset, axis=0) for offset, w in zip(offsets, window, strict=True))


with np.errstate(invalid="ignore", divide="ignore"):
  gamma_mean = windowed(amounts) / in_window
  gamma_variance = windowed(amounts**2) / in_window - gamma_mean**2


def gamma_score(x, shape):
  """The normal score of x > 0 under a Gamma distribution of scale 1. Computed from logarithms: the probabilities of the
  extremes are too small for floats, and beyond e⁻⁷⁰⁰ scipy's logarithms are infinite: there, the first term of the
  expansion of each tail, with the sum of the others bounded by a geometric series."""
  upper, lower = stats.gamma.logsf(x, shape), stats.gamma.logcdf(x, shape)
  density = (shape - 1) * np.log(x) - x - special.gammaln(shape)
  far, near = ~np.isfinite(upper), ~np.isfinite(lower)
  upper[far] = (density - np.log1p(-(shape - 1) / np.maximum(x, shape)))[far]
  lower[near] = (density + np.log(x / shape) - np.log1p(-np.minimum(x, shape) / (shape + 1)))[near]
  # The quantile of the smaller of the two probabilities.
  return np.where(upper < lower, -special.ndtri_exp(upper), special.ndtri_exp(lower))


def gamma_scores(selected):
  """The scores of the wet days among the selected ones, and the number of those without one: no spread in the window, or
  an amount of exactly the threshold."""
  scores, missing = [], 0
  for day in np.flatnonzero(selected):
    rainy = np.flatnonzero(wet[day])
    mean, variance = (statistic[day_of_year[day], rainy] for statistic in (gamma_mean, gamma_variance))
    x = amounts[day, rainy].astype(float)
    ok = (variance > 1e-6 * mean**2) & (x > 0)
    missing += (~ok).sum()
    scores.append(gamma_score(x[ok] * mean[ok] / variance[ok], mean[ok] ** 2 / variance[ok]))
  return np.concatenate(scores), missing


def tails(z):
  """Moments and tails of normalized values."""
  z = z.astype(float)
  assert np.isfinite(z).all()
  absolute = np.abs(z)
  return {
    "mean": z.mean(),
    "std": z.std(),
    "skewness": stats.skew(z),
    "P(|z| > 3)": (absolute > 3).mean(),
    "P(|z| > 5)": (absolute > 5).mean(),
    "largest |z|": absolute.max(),
  }


rows, histograms = {}, {}
edges = np.linspace(-6, 6, 121)
scales = {}
for period, selected in {"fitted": TRAIN, "after": ~TRAIN}.items():
  scores, missing = gamma_scores(selected)
  encodings = {
    "occurrence anomaly": occurrence[selected].ravel(),
    "log anomaly, wet days": amount[selected][wet[selected]],
    "ssrd anomaly": radiation_anomaly[selected].ravel(),
    "Gamma score, wet days": scores,
  }
  for name, values in encodings.items():
    if name in ("occurrence anomaly", "log anomaly, wet days"):
      values = values / scales.setdefault(name, values.std())
    rows[name, period] = tails(values)
    histograms[name, period] = np.histogram(np.clip(values, -6, 6), edges, density=True)[0]
  print(f"{period}: wet days without a Gamma score: {missing / wet[selected].sum():.4%}")
normal = {"mean": 0, "std": 1, "skewness": 0, "P(|z| > 3)": 2 * stats.norm.sf(3), "P(|z| > 5)": 2 * stats.norm.sf(5)}
rows["N(0, 1)", ""] = normal
print(pd.DataFrame(rows).T.to_string(float_format=lambda value: f"{value:.4g}"))

# %%
centers = (edges[:-1] + edges[1:]) / 2
figure, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True, layout="constrained")
for axis, name in zip(axes, encodings, strict=True):
  axis.plot(centers, stats.norm.pdf(centers), color=GREY, lw=1.5, ls="--", label="N(0, 1)")
  axis.step(centers, histograms[name, "fitted"], where="mid", color=BLUE, lw=1.5, label="fitted")
  axis.step(centers, histograms[name, "after"], where="mid", color=ORANGE, lw=1.5, label="after")
  axis.set(title=name, yscale="log", ylim=(1e-6, 5), xlabel="value / std")
axes[0].set_ylabel("density")
axes[0].legend(fontsize="small")
plt.show()

# %% [markdown]
# - The **log anomaly** is close to normal in both periods: 0.35 % of the values beyond 3 standard deviations in the
#   years fitted, 0.43 % after them, and none beyond 6.2.
# - The **Gamma score** is closer to normal in the years fitted, but not after them: 0.014 % of the wet days are
#   beyond 5, 27 times more than before, up to 994. These are wet days where the standard deviation rested on a few
#   similar ones. Earlier versions of this analysis clipped the score at 5, which hid them.
# - The **occurrence anomaly** is bounded, and its mean after the years fitted is −0.008 standard deviations: slightly
#   fewer wet days than expected.
# - The **anomaly of ssrd** keeps its negative skewness, the same in both periods, with 1.5 % of the values beyond 3
#   standard deviations: a scale per level cannot change the shape of a distribution. The models also see the
#   radiation at the top of the atmosphere, from which they can tell how much there was to lose.

# %% [markdown]
# ## 6. Stationarity
#
# A model trained on some years and used on others assumes that the statistics of its inputs do not change. Two
# complementary tests, on each daily series at the places above, over the whole record:
#
# - **ADF** (augmented Dickey-Fuller) assumes a random walk: a small p-value rejects it;
# - **KPSS** assumes a series stationary around a constant level: a small p-value rejects it.
#
# With 12,000 days the tests detect any slow drift, however small, and they look at the mean only. So the drift itself
# is shown too: running means over a year, and maps of the trend.


# %%
def bound(p, low, high):
  return f"≥ {high}" if p >= high else f"≤ {low}" if p <= low else f"{p:.2g}"


metrics = {"occurrence": occurrence, "log amount": amount, "ssrd": radiation_anomaly}
rows = {}
for place, cell in cells.items():
  for name, values in metrics.items():
    series = np.asarray(values[:, cell], float)
    rows[place, name] = {
      "ADF p-value": bound(adfuller(series, autolag="AIC", result_object=True).pvalue, 1e-10, 1),
      "KPSS p-value": bound(kpss(series, regression="c", nlags="auto", result_object=True).pvalue, 0.01, 0.1),
    }
print(pd.DataFrame(rows).T.to_string())

# %%
figure, axes = plt.subplots(len(cells), 1, figsize=(12, 14), sharex=True, layout="constrained")
for axis, (place, cell) in zip(axes, cells.items(), strict=True):
  for (name, values), colour in zip(metrics.items(), (ORANGE, BLUE, AQUA), strict=True):
    axis.plot(dates, pd.Series(values[:, cell]).rolling(365, center=True).mean(), color=colour, lw=1.5, label=name)
  axis.axhline(0, color=GREY, lw=0.5)
  axis.axvline(pd.Timestamp("2019-06-30"), color=GREY, lw=0.8, ls="--")
  axis.set_title(place, fontsize="medium")
axes[0].legend(fontsize="small", loc="upper left", ncols=3)
axes[0].text(pd.Timestamp("2019-08-01"), axes[0].get_ylim()[0], "after the fit", fontsize="small", va="bottom")
plt.show()

# %% [markdown]
# **Trend maps.** The least-squares trend of the annual means over 1993–2025, per decade. For the log anomaly the
# annual mean is over wet days (cells with fewer than 20 years with a wet day are left out). `ssrd` was detrended over
# the years fitted: what is left is what the trend did not anticipate.

# %%
years = np.arange(1993, 2026)
annual = {name: [] for name in metrics}
for number in years:
  selected = dates.year == number
  rainy_days = wet[selected].sum(axis=0)
  annual["occurrence"].append(occurrence[selected].mean(axis=0))
  annual["log amount"].append(
    np.where(rainy_days > 0, amount[selected].sum(axis=0) / np.maximum(rainy_days, 1), np.nan)
  )
  annual["ssrd"].append(radiation_anomaly[selected].mean(axis=0))

figure, axes = plt.subplots(1, 3, figsize=(20, 4), layout="constrained")
limits = {"occurrence": 0.1, "log amount": 0.15, "ssrd": 0.15}
units = {"occurrence": "wet-day frequency", "log amount": "ln ratio", "ssrd": "std"}
for axis, (name, values) in zip(axes, annual.items(), strict=True):
  values = np.stack(values).astype(float)
  valid = np.isfinite(values)
  x = np.where(valid, ((years - years.mean()) / 10)[:, None], np.nan)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # cells without any wet day
    dx, dy = x - np.nanmean(x, axis=0), values - np.nanmean(values, axis=0)
    trend = np.nansum(dx * dy, axis=0) / np.nansum(dx**2, axis=0)
  trend[valid.sum(axis=0) < 20] = np.nan
  options = {"cmap": "BrBG" if name != "ssrd" else "PuOr_r", "vmin": -limits[name], "vmax": limits[name]}
  draw(axis, trend, f"Trend of the {name} anomaly", f"{units[name]} per decade", **options)
  ok = np.isfinite(trend)
  rms = np.sqrt((trend[ok] ** 2) @ area[ok] / area[ok].sum())
  mean = trend[ok] @ area[ok] / area[ok].sum()
  print(
    f"{name}: mean trend {mean:+.4f}, rms {rms:.4f}, from {np.nanmin(trend):+.3f} to {np.nanmax(trend):+.3f} "
    f"{units[name]} per decade"
  )
plt.show()

# %% [markdown]
# ADF rejects a random walk for every series. KPSS does not reject a constant level in the central equatorial Pacific,
# the Bay of Bengal, Derna and the North Atlantic. It does in the West Pacific warm pool, where El Niño and La Niña
# move the running means of all three by up to 0.8 standard deviations and longer, decadal swings are visible; in the
# central Arctic, for precipitation; and in the Sahel, for the occurrence and `ssrd`.
#
# The maps show where the trends are: fewer wet days over the Congo basin, the Amazon and the central equatorial
# Pacific (by up to 0.11 in frequency per decade, over the Congo basin), more over the Barents and Kara seas; brighter
# skies where it rains less over the ocean. Averaged over the globe they are small: a root mean square of 0.014 per
# decade for the frequency of wet days and 0.03 for the logarithm of the amount, against standard deviations of 0.4
# and 0.8. A trend of precipitation in a reanalysis over regions with few observations, as over tropical land, should
# be compared with observations before it is interpreted. This is why precipitation has no trend in the climatology.
#
# ## Summary
#
# - Precipitation is given to the models as two variables, the anomaly of the wet-day indicator and that of the
#   logarithm of the amount on wet days, both without a trend.
# - The logarithm needs no standard deviation per cell, so rare wet days no longer produce extreme values; the Gamma
#   score did, up to 994.
# - The mean logarithm is shrunk by a weight of two wet days, so that it is defined where it almost never rains.
# - Shortwave radiation is an anomaly from the seasonal cycle and trend like the other variables, without a rule for
#   the polar night, beside the radiation at the top of the atmosphere.
