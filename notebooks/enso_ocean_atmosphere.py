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
# # Forecasting and reconstructing El Niño 2023-24 with linear models and ARCO-OCEAN
#
# This notebook studies the tropical Indian and Pacific Oceans with **one family of linear statistical
# models**, vector autoregressions of principal components (PCA + VAR), fitted with
# [statsmodels](https://www.statsmodels.org) on [ARCO-OCEAN](https://stefanocampanella.github.io/arco-ocean/)
# data at 1° (the local copy made by `moby-dick download`). The same model answers two different questions:
#
# 1. **Forecast.** Given the state of the ocean today, what will it be in the coming months? The future
#    atmosphere is unknown, so the model treats it as random noise. This is the view of the
#    **Linear Inverse Model (LIM)**, a classic statistical model of ENSO.
# 2. **Reconstruction.** Given what the atmosphere did, what state was the ocean in? Nothing about the
#    ocean is observed after a starting day: the model is driven by the observed atmosphere only. This
#    is the setting of an **ocean reanalysis** forced by an atmospheric reanalysis, and of recent
#    deep-learning **ocean emulators** such as
#    [Subel & Zanna (2024)](https://arxiv.org/abs/2402.04342), driven by wind stress and air temperature.
#
# Driving the ocean with the atmosphere assumes that the atmosphere is **exogenous**: that it can be
# taken as given, without modelling how the ocean acts back on it. We test this assumption for the two
# atmospheric variables we use, and discuss its consequences for the air temperature.
#
# **ENSO in short.** El Niño (La Niña) is the warm (cold) phase of the El Niño-Southern Oscillation, a
# coupled ocean-atmosphere oscillation of the tropical Pacific with a period of 2-7 years
# ([McPhaden, Zebiak & Glantz, 2006](https://doi.org/10.1126/science.1132588)). Its sea surface
# temperature (SST) anomalies are measured in the **Niño 3.4 region** (5°S-5°N, 170°W-120°W), and the
# **Oceanic Niño Index (ONI)** built from them is used to declare El Niño and La Niña. The
# [ONI tutorial](https://github.com/stefanocampanella/arco-ocean/blob/main/notebooks/oni.py) introduces
# both. The models are trained on 1993-2022 and tested on what followed, the **2023-24 El Niño**.
#
# **Domain and variables.** We use the domain of the classic LIM study of tropical SST by [Penland & Sardeshmukh
# (1995)](https://journals.ametsoc.org/view/journals/clim/8/8/1520-0442_1995_008_1999_togots_2_0_co_2.xml), the
# tropical Indo-Pacific between 30°S and 30°N, 30°E and 70°W. They used monthly SST (3-month running means on a 4° ×
# 10° grid, 1950-1990); we use daily fields at 1°:
#
# | Variable | Role |
# |---|---|
# | SST, `thetao` at the top level | ocean state |
# | sea surface height, `zos` | ocean state |
# | zonal wind at 10 m, `10u` | forcing of the reconstruction |
# | air temperature at 2 m, `2t` | forcing of the reconstruction |
#
# The ocean variables come from the GLORYS12 ocean reanalysis, the atmospheric ones from the ERA5
# atmospheric reanalysis, both regridded to 1° in ARCO-OCEAN. We use the values at every grid point, as
# an emulator would, rather than averages over regions.
#
# **Running it.** It takes about 20 minutes and 4 GB of memory.
#
# **Credits.** Generated using E.U. Copernicus Marine Service Information
# ([10.48670/moi-00021](https://doi.org/10.48670/moi-00021)). Contains modified Copernicus Climate Change
# Service information 2026 ([10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47)). Neither the
# European Commission nor ECMWF nor Mercator Ocean International is responsible for any use that may be
# made of the Copernicus information or data it contains.

# %%
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss

from mobydick.config import get_data_dir
from mobydick.data import climatology
from mobydick.data.source import open_store

# KPSS tabulates p-values only between 0.01 and 0.1 and warns outside that range: the printed bound is enough.
warnings.simplefilter("ignore", InterpolationWarning)

# %% [markdown]
# ## 1. Data
#
# The daily dataset, opened lazily: values are read when they are needed.

# %%
dataset = open_store(str(get_data_dir() / "1p0" / "dataset.zarr"), io_threads=16)
dataset[["thetao", "zos", "10u", "2t"]]

# %% [markdown]
# The domain: longitudes in ARCO-OCEAN go from 0° to 360°, so 30°E-70°W is 30°E-290°E.

# %%
domain = {"lat": slice(-30, 30), "lon": slice(30, 290)}
dates = pd.DatetimeIndex(dataset.time.values)
lat = dataset.lat.sel(lat=domain["lat"]).values
lon = dataset.lon.sel(lon=domain["lon"]).values
print(f"{lat.size} × {lon.size} cells, {len(dates)} days from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")

# %% [markdown]
# **Weighting by sea area.** Many cells of the domain are land (Africa, Asia, Australia, the Americas,
# the islands in between) and some are partly land. ARCO-OCEAN gives the share of sea of each cell
# (`seafrac`) and its area (`areacello`): their product is the cell's area of sea, w. We keep the cells
# with some sea, for the atmosphere too, since only the air above the sea acts on the ocean, and we
# weight each cell by w: in the principal component analysis and in the scores, a coastal cell counts by
# its share of sea, and a cell at 30° of latitude, whose area is cos 30° ≈ 0.87 times that of a cell on
# the equator, counts less.

# %%
seafrac = dataset.seafrac.isel(depth=0).sel(**domain).values
sea_area = (seafrac * dataset.areacello.sel(**domain).values).ravel()
ocean = sea_area > 0  # the cells we keep, as a flat mask over the grid
weight = sea_area[ocean] / sea_area[ocean].mean()  # normalized: on average 1
sqrt_w = np.sqrt(weight)
print(
  f"{ocean.size} cells: {(~ocean).sum()} land, {((seafrac > 0) & (seafrac < 1)).sum()} partly land, {ocean.sum()} kept"
)

# The latitude and longitude of each kept cell.
cell_lat = np.repeat(lat, lon.size)[ocean]
cell_lon = np.tile(lon, lat.size)[ocean]

# The Niño 3.4 box (5°S-5°N, 190°E-240°E), for the ONI.
nino34 = (np.abs(cell_lat) <= 5) & (cell_lon >= 190) & (cell_lon <= 240)
w34 = weight[nino34] / weight[nino34].sum()  # weights of the box average
print(f"Niño 3.4: {nino34.sum()} cells")


def to_map(values):
  """Put values of the kept cells back on the lat-lon grid, with NaN on land, for plotting."""
  grid = np.full(ocean.size, np.nan, dtype="float32")
  grid[ocean] = values
  return grid.reshape(lat.size, lon.size)


# %% [markdown]
# **Reading one field.** We read the whole daily series of a variable over the domain and keep the cells with sea. Its
# **anomalies** are what is left after removing the seasonal cycle and the trend of each cell, fitted together by least
# squares as moby-dick does for its models (`mobydick.data.climatology`): a constant, a straight line and 4 harmonics of
# the year. Only the **training years, 1993-2022,** are fitted; the line and the cycle are extrapolated to the years
# after them, so that the test years stay unseen. Fitting the two together matters: a seasonal cycle of a warming ocean
# computed on its own contains part of the trend, and steps back by a year of trend every 1 January.

# %%
train_end = pd.Timestamp("2022-12-31")
n_train = (dates <= train_end).sum()  # the training days are the first n_train rows
epoch = np.datetime64("2008-01-01")  # the middle of the training years
terms = climatology.basis(dataset["time"], epoch, harmonics=4).values  # (days, constant, trend, cosines and sines)


def read_anomalies(variable):
  """Daily anomalies of one variable at the kept cells, an array of (days, cells), and the trend per year of each."""
  values = dataset[variable]
  if "depth" in values.dims:  # thetao: keep the top level only
    values = values.isel(depth=0)
  values = values.sel(**domain).load()
  coefficients = climatology.fit(values[:n_train], terms[:n_train], trend=True).reshape(terms.shape[1], -1)[:, ocean]
  anomalies = values.values.reshape(len(dates), -1)[:, ocean] - (terms @ coefficients).astype("float32")
  return anomalies, coefficients[1]


# %% [markdown]
# ## 2. From fields to principal components
#
# Each field goes through three steps.
#
# **Standardizing.** The anomalies are divided by their standard deviation at each cell over the training days,
#
# $$z = \frac{x - \mathrm{normal}}{\mathrm{std}},$$
#
# so that all variables, and all cells, are on the same scale. (moby-dick's models divide by one number per variable and
# level instead; for a principal component analysis over many cells, a scale per cell keeps the most variable regions
# from deciding the patterns alone.)
#
# **No drift.** The models below assume stationary series, whose statistics don't change in time. The long-term change,
# such as the warming of the ocean, was removed with the climatology.
#
# **Principal component analysis (PCA).** A VAR on 10,000 cells is impossible: it would need 10,000
# coefficients per lag in each of 10,000 equations. But neighbouring cells share most of their
# variability. PCA finds the spatial patterns, the empirical orthogonal functions (EOFs) $e_k$, that
# explain the most variance, and describes each day's field by a few numbers, the principal components
# (PCs):
#
# $$z(t, \text{cell}) \approx \bar z(\text{cell}) + \sum_{k=1}^{K} \mathrm{PC}_k(t)\, e_k(\text{cell}).$$
#
# The VAR is then fitted on the PCs. To weight cells by their area of sea, each column is multiplied by
# $\sqrt{w}$ before the PCA, so that the EOFs maximize the area-weighted variance; maps are divided by
# $\sqrt{w}$ to go back. The PCA is fitted on the training days, and we keep **K = 20 components per
# field** (Penland & Sardeshmukh kept 15 of SST, and checked that 10 or 20 gave the same conclusions).
# Each field gets its own PCA, so that no field dominates the others and each PC belongs to one variable.
#
# The function returns the daily PCs and keeps what we need later: the PCA (to turn PCs back into maps); the trends; the
# standard deviations (to turn the predicted SST back into °C for the ONI); the Niño 3.4 average of the field; and, for
# the ocean, the observed field from 2021 on, to score the models against.

# %%
first_kept = dates.get_loc(pd.Timestamp("2021-01-01"))  # observed ocean fields kept from here on
test_days = dates[first_kept:]
n_pcs = 20


def load_field(name, variable, keep_test=False):
  """Read, standardize and reduce one field to its leading principal components."""
  z, trend = read_anomalies(variable)
  std = z[:n_train].std(axis=0)
  z /= std
  field = {"std": std, "trend": trend}
  field["nino34"] = pd.Series(z[:, nino34] @ w34, index=dates)  # Niño 3.4 average
  if keep_test:
    field["test"] = z[first_kept:].copy()

  # PCA of the area-weighted field, fitted on the training days.
  weighted = z * sqrt_w
  pca = PCA(n_components=n_pcs, random_state=0).fit(weighted[:n_train])
  columns = [f"{name} PC{k + 1}" for k in range(n_pcs)]
  field["pca"] = pca
  field["pcs"] = pd.DataFrame(pca.transform(weighted), index=dates, columns=columns)
  print(f"{name}: {n_pcs} PCs explain {pca.explained_variance_ratio_.sum():.0%} of the variance")
  return field


fields = {}
for name, variable in [("SST", "thetao"), ("zos", "zos"), ("10u", "10u"), ("2t", "2t")]:
  fields[name] = load_field(name, variable, keep_test=name in ("SST", "zos"))


def to_field(pcs, name):
  """Turn PCs of one field (a DataFrame with its PC columns) back into z at the kept cells."""
  pca = fields[name]["pca"]
  weighted = pcs[fields[name]["pcs"].columns].values @ pca.components_ + pca.mean_
  return (weighted / sqrt_w).astype("float32")


# %% [markdown]
# **The trends.** The linear trend of the anomalies at each cell, over 1993-2022, per decade:

# %%
units = {"SST": ("°C", 1), "zos": ("cm", 100), "10u": ("m/s", 1), "2t": ("°C", 1)}  # unit, factor from the data
fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, layout="constrained")
for ax, (name, field) in zip(axes, fields.items(), strict=True):
  unit, factor = units[name]
  trend = to_map(10 * field["trend"] * factor)
  limit = np.nanpercentile(np.abs(trend), 99)
  mesh = ax.pcolormesh(lon, lat, trend, cmap="RdBu_r", vmin=-limit, vmax=limit)
  ax.set(title=f"Linear trend of {name}, 1993-2022", ylabel="lat (°N)", aspect="equal")
  fig.colorbar(mesh, ax=ax, shrink=0.8, label=f"{unit} per decade")
axes[-1].set_xlabel("lon (°E)")
# %% [markdown]
# To compare with published values, the trends averaged over a few regions (weighted by sea area):

# %%
regions = {  # name: (south, north, west, east), in °N and °E
  "whole domain (30°S-30°N, 30°E-70°W)": (-30, 30, 30, 290),
  "tropical Indian Ocean (15°S-15°N, 40°E-100°E)": (-15, 15, 40, 100),
  "western tropical Pacific (10°S-10°N, 130°E-170°E)": (-10, 10, 130, 170),
  "central equatorial Pacific (5°S-5°N, 160°E-150°W)": (-5, 5, 160, 210),
  "Niño 3.4 (5°S-5°N, 170°W-120°W)": (-5, 5, 190, 240),
  "Niño 3, eastern equatorial Pacific (5°S-5°N, 150°W-90°W)": (-5, 5, 210, 270),
}


def regional_trend(name, south, north, west, east):
  """Area-weighted mean trend per decade, in physical units, over a lat-lon box."""
  factor = units[name][1]
  inside = (cell_lat >= south) & (cell_lat <= north) & (cell_lon >= west) & (cell_lon <= east)
  return 10 * factor * np.average(fields[name]["trend"][inside], weights=weight[inside])


rows = {}
for region, box in regions.items():
  rows[region] = {f"{name} ({units[name][0]} per decade)": regional_trend(name, *box) for name in fields}
pd.DataFrame(rows).T.round(2)

# %% [markdown]
# Over 1993-2022, compared with published estimates:
#
# - **SST** warmed by 0.12 °C per decade on average over the domain, and by about 0.19 °C per decade in the
#   tropical Indian Ocean and the western tropical Pacific, while the central and eastern equatorial
#   Pacific cooled slightly (0 to −0.07 °C per decade). The average is close to the warming of the
#   ocean between 60°S and 60°N reported by the
#   [Copernicus Climate Change Service](https://climate.copernicus.eu/climate-indicators/sea-surface-temperature),
#   about 0.6 °C over the last four decades (0.15 °C per decade). The contrast between a warming western
#   Pacific and an eastern Pacific that hasn't warmed is the strengthening of the east-west SST gradient
#   across the equatorial Pacific discussed by
#   [Seager et al. (2019)](https://doi.org/10.1038/s41558-019-0505-x).
# - **Sea level** rose by 3.0 cm per decade on average (3.0 mm per year), close to the rise of the global
#   mean sea level measured by satellite altimetry since 1993, about 3 ± 0.4 mm per year
#   ([Nerem et al., 2018](https://doi.org/10.1073/pnas.1717312115)). It rose most in the western tropical
#   Pacific (5.0 mm per year) and least in the east (1.9 mm per year in Niño 3): the pattern of high
#   western and low eastern Pacific trends described for 1993-2009 by
#   [Merrifield (2011)](https://doi.org/10.1175/2011JCLI3932.1).
# - **The zonal wind** became more easterly over the central equatorial Pacific (−0.44 m/s per decade:
#   the trade winds blow from the east, so a negative trend is a strengthening), as in the intensification
#   of the Pacific trade winds over the two decades before 2014 reported by
#   [England et al. (2014)](https://doi.org/10.1038/nclimate2106).
# - **The air temperature** follows SST, with 0.13 °C per decade on average.
#
# The periods and the datasets differ, so the agreement is in the pattern and the order of magnitude, not
# in exact values.
#
# **The principal components.** The share of variance kept by the first components of each field, and
# the first EOF of each:

# %%
fig, ax = plt.subplots(figsize=(6, 3))
for name, field in fields.items():
  ax.plot(np.arange(1, n_pcs + 1), np.cumsum(field["pca"].explained_variance_ratio_), marker=".", label=name)
ax.set(
  xlabel="number of components",
  ylabel="share of variance",
  title="Cumulative explained variance",
  xticks=[1, 5, 10, 15, 20],
)
ax.legend(fontsize="small")

fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, layout="constrained")
for ax, (name, field) in zip(axes, fields.items(), strict=True):
  eof = to_map(field["pca"].components_[0] / sqrt_w)
  limit = np.nanmax(np.abs(eof))
  mesh = ax.pcolormesh(lon, lat, eof, cmap="RdBu_r", vmin=-limit, vmax=limit)
  share = field["pca"].explained_variance_ratio_[0]
  ax.set(title=f"First EOF of {name} ({share:.0%} of the variance)", ylabel="lat (°N)", aspect="equal")
  fig.colorbar(mesh, ax=ax, shrink=0.8)
axes[-1].set_xlabel("lon (°E)")
# %% [markdown]
# The first EOFs are the patterns of ENSO (McPhaden et al., 2006): SST anomalies of one sign across the
# central and eastern equatorial Pacific, and of the same sign over much of the Indian Ocean; sea surface
# height rising in the eastern Pacific and falling in the western; zonal wind anomalies over the central
# Pacific, of the opposite sign over the Indian Ocean; and an air temperature pattern much like the SST
# one. They explain 7-19% of the daily variance, and 20 components 46-57%: daily fields at 1° contain much
# small-scale variability that a few patterns can't describe. For comparison, Penland & Sardeshmukh's
# first EOF explained 31%, and their 15 EOFs 67%, of the variance of 3-month means on a 4° × 10° grid.
#
# The first three PCs of each field, day by day (thin lines) and averaged over a year (thick lines); the
# vertical line is the end of the training period. A PC is in the units of the weighted z-scores, summed
# over the cells, so its scale is arbitrary; its sign is arbitrary too, as that of its EOF.

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, layout="constrained")
for ax, (name, field) in zip(axes, fields.items(), strict=True):
  for k in range(3):
    pc = field["pcs"].iloc[:, k]
    ax.plot(pc, color=f"C{k}", lw=0.3, alpha=0.5)
    ax.plot(pc.rolling(365, center=True).mean(), color=f"C{k}", lw=2, label=f"PC{k + 1}")
  ax.axvline(train_end, color="k", lw=1)
  ax.axhline(0, color="grey", lw=0.5)
  ax.set(title=name)
  ax.legend(fontsize="small", loc="upper left", ncols=3)

# %% [markdown]
# The first PCs of SST, `zos` and `2t` follow ENSO: their yearly means peak in the El Niño years 1997-98,
# 2015-16 and 2023-24, and dip in La Niña years such as 1999-2000, 2010-11 and 2021-22. The PCs of the wind
# vary much more from day to day than from year to year. The first PCs wander for years, and 30 years
# contain only a handful of their swings: this is why the stationarity tests below can only be a rough
# check.
#
# **Stationarity.** The models below assume that the PCs are *stationary*: that their mean, variance and
# correlations don't change in time. Two complementary tests, on the first three PCs of each field over
# the training years:
#
# - **ADF** (augmented Dickey-Fuller) assumes a *random walk*, a series that never returns to a mean: a
#   small p-value rejects it;
# - **KPSS** assumes stationarity: a small p-value rejects it.
#
# The tests have limits worth knowing. They look at one series at a time, while the model has 20-80. The
# trend has already been removed. And above all, 30 years of daily data are many
# points (about 11,000), but they contain only a few cycles of ENSO, and fractions of slower,
# decadal variations: a series that wanders for decades is hard to tell apart from a random walk in 30
# years, whatever the number of days. So the tests are a rough check. The more direct check for our
# models is whether the fitted VAR is *stable*, section 4.

# %%
rows = {}
for name, field in fields.items():
  for k in range(3):
    series = field["pcs"].iloc[:n_train, k]
    adf_p = adfuller(series, autolag="AIC", result_object=True).pvalue
    kpss_p = kpss(series, regression="c", nlags="auto", result_object=True).pvalue
    # KPSS tabulates p-values only between 0.01 and 0.10: at either end the value is a bound.
    kpss_text = "≥ 0.10" if kpss_p >= 0.1 else "≤ 0.01" if kpss_p <= 0.01 else f"{kpss_p:.2f}"
    rows[f"{name} PC{k + 1}"] = {"ADF p-value": f"{adf_p:.1e}", "KPSS p-value": kpss_text}
print(pd.DataFrame(rows).T.to_string())

# %% [markdown]
# ADF rejects a random walk at the 5% level for every PC except the first of `2t` (p = 0.06), narrowly for the first
# of SST and `zos` (p = 0.04 and 0.05); KPSS rejects stationarity at the 5% level only for the third PCs of SST and
# `zos` (p = 0.03). So the first PCs of SST, `zos` and `2t`, which follow ENSO, are borderline for both tests: with
# the few slow swings seen above, 30 years can't tell apart a slowly varying stationary series from a random walk. The
# models below are all stable, which is the property the forecasts need.
#
# ## 3. How the models are evaluated
#
# Every model is trained on 1993-2022 and then kept fixed. Forecasts start on the **last day of each
# month from December 2022 to June 2024**, from before the onset of El Niño to its decay, and go
# **365 days ahead**; each uses only the data up to its start date (its *initialization*). The
# reconstructions are single runs from 31 December 2022 on, but they are scored on the **same target days**
# (initialization + lead), so that all numbers are comparable.
#
# The scores compare the predicted and observed fields of SST and `zos`, in units of z, over the
# whole domain, with cells weighted by their area of sea w. For a lead of h days, with $f$ and $o$ the
# predicted and observed values on the target day of each initialization i:
#
# - **skill** against climatology,
#
#   $$\mathrm{skill}(h) = 1 - \frac{\sum_{i,\,\text{cell}} w\,(f - o)^2}{\sum_{i,\,\text{cell}} w\,o^2},$$
#
#   1 is perfect, 0 is no better than climatology (zero anomaly), negative is worse;
# - **anomaly correlation coefficient** (ACC), the correlation of the predicted and observed maps of a day,
#
#   $$\mathrm{ACC} = \frac{\sum_\text{cell} w\, f\, o}{\sqrt{\sum_\text{cell} w f^2 \sum_\text{cell} w o^2}},$$
#
#   averaged over the initializations. It measures how well the pattern is reproduced, whatever its
#   amplitude (1 is perfect).
#
# Two references need no model: **persistence** (the field of the initialization date, held fixed), and
# the **observed PCs**, the observed field described by its 20 components per field only: the best any
# model of these PCs could do. With 19 forecasts of a single event, the scores are indicative, not
# precise estimates of skill.

# %%
inits = pd.date_range("2022-12-31", "2024-06-30", freq="ME")  # month ends
H = 365  # days ahead
leads = np.arange(1, H + 1)
report = [7, 30, 90, 180, 365]  # the leads shown in the tables
day = pd.Timedelta(days=1)
plume_inits = pd.to_datetime(["2023-01-31", "2023-04-30", "2023-07-31", "2023-10-31"])


def acc(forecast, observed):
  """Anomaly correlation of forecast and observed maps, one per row (day), weighted by sea area."""
  covariance = (weight * forecast * observed).sum(axis=1)
  variances = (weight * forecast**2).sum(axis=1) * (weight * observed**2).sum(axis=1)
  return covariance / np.sqrt(variances)


# %% [markdown]
# ## 4. Forecast: PCA + VAR, the LIM view
#
# A VAR model predicts today's vector of PCs from the previous p days,
#
# $$y_t = c + A_1 y_{t-1} + \dots + A_p y_{t-p} + e_t,$$
#
# where $e_t$ is white noise. The forecast model is a VAR on the PCs of the two ocean fields, SST and
# `zos`; the atmosphere is not in the model. As a reference, a second VAR uses the SST PCs only, to show
# what sea surface height adds.
#
# **The order p**, how many past days the model uses, is chosen by the **Bayesian information
# criterion** (BIC). A longer memory always fits the training data better, but each day adds
# coefficients to estimate. BIC balances the two: with Σ the covariance of the one-day-ahead errors over
# T days, and n the number of coefficients,
#
# $$\mathrm{BIC} = \ln\det\Sigma + \frac{\ln T}{T}\,n,$$
#
# and the order with the lowest value wins. We try orders up to 30 days.

# %%
ocean_pcs = pd.concat([fields["SST"]["pcs"], fields["zos"]["pcs"]], axis=1).asfreq("D")
sst_pcs = fields["SST"]["pcs"].asfreq("D")
lim = VAR(ocean_pcs[:train_end]).fit(maxlags=30, ic="bic")
lim_sst = VAR(sst_pcs[:train_end]).fit(maxlags=30, ic="bic")
print(f"SST + zos: {ocean_pcs.shape[1]} PCs, order {lim.k_ar}")
print(f"SST only:  {sst_pcs.shape[1]} PCs, order {lim_sst.k_ar}")

# %% [markdown]
# **Diagnostics.** Before forecasting, three checks of each fitted model, collected in one table for all
# the models of this notebook.
#
# **1. Stability.** Each eigenvalue of the VAR's dynamics (the inverse of a root of its characteristic
# polynomial) is a *mode* that shrinks by its modulus every day: by a factor e in an *e-folding time*
# −1 / ln|eigenvalue|, and oscillates if complex. The model is stable (stationary) if all moduli are below
# 1; the largest gives the slowest mode.
#
# **2. Whiteness of the residuals.** If the model has captured all the linear predictability, its
# residuals (the one-day-ahead errors on the training days) are uncorrelated with their own past and with
# each other's past. Let $r_{ij}(h)$ be the correlation between residual i today and residual j h days
# earlier. The **Portmanteau test** (the multivariate version of the Ljung-Box test) adds up these
# correlations, squared, for every pair (i, j) of the k series and every lag h from 1 to 40 days. For
# residuals that are not correlated with each other on the same day, its statistic is
#
# $$Q \approx T \sum_{h=1}^{40} \sum_{i,j} r_{ij}(h)^2.$$
#
# If the residuals are white noise, each $\sqrt{T}\,r_{ij}(h)$ is a random number of mean 0 and standard
# deviation 1, so each term $T r_{ij}(h)^2$ is 1 on average, and Q follows a χ² distribution whose number
# of degrees of freedom (df), k²(40 − p), is its mean: Q/df is about 1. The p-value is the probability of
# a Q at least as large as the one observed, if the residuals were white noise.
#
# What the test **doesn't** say is *how much* correlation is left. Each correlation enters multiplied by
# T. With T ≈ 11,000 days, a correlation of 0.03 adds T × 0.03² ≈ 10 to Q instead of 1: if every
# correlation were 0.03, Q/df would be about 11, and the p-value would be indistinguishable from 0. Yet a
# correlation of 0.03 explains 0.03² ≈ 0.1% of the variance of a residual: nothing that matters. With so
# many days the test detects any leftover correlation, however small; the p-value measures our *certainty*
# that some correlation is left, not its *size*. So the table also shows three measures of size:
#
# - the **root mean square** of all the leftover correlations, $\sqrt{\text{mean}\ r^2}$. For white noise
#   it is about $1/\sqrt{T} \approx 0.0096$, the typical size of a correlation due to chance alone; and Q/df
#   is roughly the mean of $r^2$ divided by its value for white noise, 1/T;
# - the **largest** |r|;
# - the share of correlations **beyond the noise level** ±2/√T ≈ ±0.02, the range of 95% of the
#   correlations of white noise. Even for white noise about 5% are beyond it.
#
# **3. In-sample R².** For each field, the share of the variance of its PCs that the model explains one
# day ahead, on the training days:
#
# $$R^2 = 1 - \frac{\text{variance of the residuals}}{\text{variance of the PCs}},$$
#
# with the variances summed over the field's PCs. It describes how well the model fits the data it was
# trained on, one step at a time. Its limitations:
#
# - **it is dominated by persistence.** Daily PCs change little from one day to the next, so even the
#   "model" that predicts today's values with yesterday's has an R² close to 1. The table shows this R² of
#   persistence, $1 - \mathrm{var}(y_t - y_{t-1}) / \mathrm{var}(y_t)$, next to the model's: what the model
#   adds is the difference;
# - **it is in-sample:** measured on the data used to fit the coefficients, it is optimistic, more so the
#   more coefficients the model has;
# - **it is one step ahead:** a forecast of 365 days chains 365 steps, and small errors in the dynamics,
#   invisible in one step, grow along the chain;
# - **it is measured on the PCs only:** the variance left out by the truncation to 20 PCs doesn't count;
# - **it can't tell a cause from a consequence:** an input that merely reflects the predicted variable
#   (section 9) raises R² as much as a true forcing.
#
# The forecasts of section 8 are the real test.


# %%
def leftover_correlations(residuals, nlags=40):
  """Correlations left in the residuals at lags 1 to nlags, between every pair of series (each with
  itself too): r[lag - 1, i, j] correlates series i today with series j `lag` days earlier."""
  e = np.asarray(residuals)
  e = (e - e.mean(axis=0)) / e.std(axis=0)
  r = np.array([e[lag:].T @ e[:-lag] / len(e) for lag in range(1, nlags + 1)])
  noise_level = 2 / np.sqrt(len(e))  # 95% of the correlations of white noise are within ±noise_level
  return r, noise_level


def diagnostics(fit):
  """Stability, whiteness of the residuals and in-sample R² per field of a fitted VAR(X)."""
  largest = np.abs(1 / fit.roots).max()
  test = fit.test_whiteness(nlags=40, adjusted=True)  # adjusted: the Ljung-Box form
  r, noise_level = leftover_correlations(fit.resid)
  row = {
    "order p": fit.k_ar,
    "stable": fit.is_stable(),
    "largest |eigenvalue|": round(largest, 4),
    "slowest e-folding (days)": round(-1 / np.log(largest)),
    "Q / df": test.test_statistic / test.df,
    "p-value": test.pvalue,
    "rms r": np.sqrt(np.mean(r**2)),
    "largest |r|": np.abs(r).max(),
    "|r| beyond noise": (np.abs(r) > noise_level).mean(),
  }
  data = pd.DataFrame(fit.model.endog, columns=fit.names)
  for name in fields:
    columns = [c for c in fit.names if c.startswith(f"{name} PC")]
    if not columns:
      continue
    variance = data[columns].iloc[fit.k_ar :].var().sum()
    row[f"R² {name}"] = 1 - fit.resid[columns].var().sum() / variance
    day_to_day_change = data[columns].diff().iloc[fit.k_ar :]
    row[f"R² {name}, persistence"] = 1 - day_to_day_change.var().sum() / variance
  return row


diagnostic_rows = {
  "forecast, SST only": diagnostics(lim_sst),
  "forecast, SST + zos": diagnostics(lim),
}
print(pd.DataFrame(diagnostic_rows).T.to_string())

# %% [markdown]
# BIC chooses 3 days for SST only and 4 for SST + `zos`. Both models are stable: their slowest mode decays
# with an e-folding time of 320-340 days.
#
# The Portmanteau p-values are 0, or nearly (4.3e-180 for SST only, see the table at the end of section 6): some
# correlation is left in the residuals. Its size is small: Q/df is 1.4-1.7, so the mean squared correlation is 1.4-1.7
# times that of white noise; the rms correlation is 0.011, against 0.0096 for white noise; the largest is 0.06 (SST
# only) and 0.11 (SST + `zos`); and 7-8% of the correlations are beyond the noise level, against 5% for white noise.
#
# The in-sample R² of SST is 0.996, but persistence alone gives 0.993: of the variance that persistence
# leaves unexplained (0.7%), the model explains 37-39%. For `zos`, 0.993 against 0.987, about half.
#
# **Relation to the Linear Inverse Model.** A LIM describes the anomalies x as
#
# $$\frac{dx}{dt} = L\,x + \xi,$$
#
# a linear, stable dynamics L driven by white noise ξ, which stands for the fast weather the model
# doesn't resolve. Over a time τ the expected evolution is x(t + τ) = G(τ) x(t), with
# G(τ) = exp(Lτ) = C(τ) C(0)⁻¹, where C(τ) is the covariance of the anomalies at lag τ
# (Penland & Sardeshmukh, 1995). The same ingredients are in our VAR:
#
# - a **VAR(1)** on PCs is a LIM in discrete time: its least-squares matrix *is* C(1) C(0)⁻¹, for a
#   one-day step. The state of a LIM is usually a set of EOF-truncated fields, as here;
# - a **VAR(p)** is a VAR(1) on a longer state, today and the previous p - 1 days. This absorbs the
#   memory of the daily noise (weather lasts days), which a LIM avoids by using monthly means;
# - the **eigenvalues** of the VAR are the LIM's normal modes, also called principal oscillation
#   patterns (POPs): each decays with an e-folding time, and oscillates if complex;
# - the forecast error covariance (`forecast_cov`) is the LIM's C(0) - G(τ) C(0) G(τ)ᵀ;
# - the atmosphere is part of the noise, so the forecast relaxes to climatology (zero anomaly) as the
#   lead grows.
#
# The slowest modes of the SST + `zos` model (complex eigenvalues come in conjugate pairs, shown once):


# %%
def modes(roots):
  """Decay and oscillation of each mode, from the roots of a VAR model (eigenvalue = 1 / root)."""
  eigenvalues = 1 / roots
  with np.errstate(divide="ignore"):  # real eigenvalues don't oscillate: their period is infinite
    period = 2 * np.pi / np.abs(np.angle(eigenvalues))
  table = pd.DataFrame(
    {
      "|eigenvalue|": np.abs(eigenvalues),
      "e-folding time (days)": -1 / np.log(np.abs(eigenvalues)),
      "period (days)": period,
    }
  )
  return table.sort_values("|eigenvalue|", ascending=False).round(2)  # slowest first


print(modes(lim.roots).drop_duplicates().head(8).to_string(index=False))

# %% [markdown]
# The slowest modes decay with e-folding times of 90-320 days. Several have periods of about 2-8 years (640-3,090
# days), the range of ENSO: linear models of ENSO such as the recharge oscillator ([Jin,
# 1997](https://journals.ametsoc.org/view/journals/atsc/54/7/1520-0469_1997_054_0811_aeorpf_2.0.co_2.xml)) describe it
# as such a damped oscillation. The longest period, 39 years, is longer than the training period itself, so the data
# determine it poorly.
#
# A forecast needs the last p days before the initialization date:


# %%
def forecast(model, pcs, init, steps=H):
  """Forecast of the PCs for the days after init, from the observations up to init."""
  last_days = pcs.loc[:init].values[-model.k_ar :]
  values = model.forecast(last_days, steps=steps)
  return pd.DataFrame(values, index=pd.date_range(init + day, periods=steps), columns=pcs.columns)


# %% [markdown]
# ## 5. Reconstruction: PCA + VARX, the reanalysis view
#
# **How the forcing enters.** Let y be the PCs of the ocean (SST and `zos`) on day t, and x the PCs of
# the atmosphere (`10u` and `2t`). The reconstruction model adds the atmosphere to the VAR as an
# *exogenous* input, one that is given rather than modelled (a VARX):
#
# $$y_t = c + A_1 y_{t-1} + \dots + A_p y_{t-p} + B_0 x_t + B_1 x_{t-1} + \dots + B_L x_{t-L} + e_t$$
#
# - the **A** terms are the ocean's own memory, as in the forecast model;
# - **B₀** is the atmosphere of the same day: we can use it because, in a reconstruction, the
#   atmosphere is known (a forecast could not);
# - **B₁ … B_L** let the response to the atmosphere take a few days;
# - **longer delays don't need longer forcing lags:** the forcing changes y, and the A terms carry the
#   change along. So L stays short. We choose it among 0, 1, 3 and 7 days, with BIC, as p.
#
# statsmodels' VAR takes the exogenous inputs as given columns, so the lagged copies x_t, x_{t-1}, …,
# x_{t-L} are built as columns of a table. Values of BIC are comparable only if computed on the same
# days, so every candidate (each forcing lag L, each order p up to 30) is compared on the days from the
# 38th on: the 8th, so that the longest forcing lag exists, plus 30 for the longest order. statsmodels'
# `select_order` does this for the orders; we take, for each L, the lowest value over p.


# %%
def lagged(pcs, L, F=0):
  """Columns x(t+F), ..., x(t+1), x(t), x(t-1), ..., x(t-L) of a table of PCs: the atmosphere of F days
  in the future (section 7; none by default), of the same day, and of L days in the past."""
  copies = []
  for lag in range(-F, L + 1):
    label = "t" if lag == 0 else f"t{-lag:+d}"  # "t+1", "t", "t-1", ...
    copies.append(pcs.shift(lag).add_suffix(f" ({label})"))  # shift(-1) moves tomorrow to today
  return pd.concat(copies, axis=1)


atmosphere_pcs = pd.concat([fields["10u"]["pcs"], fields["2t"]["pcs"]], axis=1).asfreq("D")
first = ocean_pcs.index[7]  # the first day on which x(t-7) exists

lowest_bic = {}
best_order = {}
candidates = {}
for L in [0, 1, 3, 7]:
  candidates[L] = VAR(ocean_pcs[first:train_end], exog=lagged(atmosphere_pcs, L)[first:train_end])
  selection = candidates[L].select_order(maxlags=30)  # BIC of every order p, on the same days
  lowest_bic[L] = min(selection.ics["bic"])
  best_order[L] = selection.bic
  print(f"forcing lag L = {L}: lowest BIC {lowest_bic[L]:.3f}, at order p = {best_order[L]}")

forcing_lag = min(lowest_bic, key=lowest_bic.get)
varx = candidates[forcing_lag].fit(best_order[forcing_lag])
print(f"chosen: L = {forcing_lag}, p = {varx.k_ar}")
diagnostic_rows["reconstruction"] = diagnostics(varx)

# %% [markdown]
# **A free run.** The reconstruction starts from the observed ocean on the last training day,
# 31 December 2022. From then on, each day is computed from the model's *own* previous days of y and
# from the *observed* atmosphere: no ocean observation enters after the start. This is what
# statsmodels' `forecast` does when every future row of the exogenous input is given, here up to the
# end of the data. The forecast model above is the same equation without the B terms.

# %%
future_forcing = lagged(atmosphere_pcs, forcing_lag)[train_end + day :]
start = ocean_pcs.loc[:train_end].values[-varx.k_ar :]  # the last p observed days
values = varx.forecast(start, steps=len(future_forcing), exog_future=future_forcing.values)
reconstruction = pd.DataFrame(values, index=future_forcing.index, columns=ocean_pcs.columns)

# %% [markdown]
# ## 6. Testing exogeneity
#
# **What "exogenous" means.** A model of the ocean and the atmosphere together, a *joint* model, would
# predict both from their past. The VARX of section 5 is a *conditional* model: it predicts the ocean
# *given* the atmosphere, and says nothing about how the atmosphere itself evolves. That is a
# simplification, and it is safe only if the atmosphere can be taken as given: as if it were set from
# outside the system, like the dial of an experiment. A variable with this property is called
# **exogenous**; one that is determined within the system, like the ocean here, **endogenous**. Two
# properties matter for us, one stronger than the other:
#
# - **Weak exogeneity: no simultaneity.** The model's errors e_t, the part of today's ocean that its past
#   and the atmosphere don't predict, must not act on the same day's atmosphere. If they do, x_t partly
#   contains e_t, and least squares, which attributes to x_t everything that goes with it, mixes two
#   things in B₀: the effect of the atmosphere on the ocean, and the effect of the ocean on the
#   atmosphere. Then B₀ is no longer the response of the ocean to the atmosphere.
# - **Strong exogeneity: weak, and no feedback.** The ocean's past must not help predict the
#   atmosphere. In a free run, the model's ocean drifts away from the true ocean, while the observed
#   atmosphere keeps following the true one. If the atmosphere depends on the ocean's past, the
#   observed atmosphere carries information about the true ocean into the run, and the run is no
#   longer driven by the atmosphere only.
#
# **The tool: a coupled VAR.** To test these properties we need a model in which the atmosphere is
# endogenous too: a VAR on the PCs of all four fields, which predicts each of them from the past of all.
# We use it only for the tests below, not to forecast. Its order is chosen by BIC, as before.

# %%
all_pcs = pd.concat([field["pcs"] for field in fields.values()], axis=1).asfreq("D")
coupled = VAR(all_pcs[:train_end]).fit(maxlags=30, ic="bic")
print(f"Coupled model: {all_pcs.shape[1]} PCs, order {coupled.k_ar}")
diagnostic_rows["coupled (for the tests)"] = diagnostics(coupled)

# %% [markdown]
# The diagnostics of all the models:

# %%
diagnostic_table = pd.DataFrame(diagnostic_rows).T
r2_columns = [c for c in diagnostic_table if c.startswith("R²")]
(
  diagnostic_table.style.format(precision=3, na_rep="")
  .format("{:.1e}", subset=["p-value"])
  .format("{:.4f}", subset=r2_columns, na_rep="")
)

# %% [markdown]
# The reconstruction (L = 1, p = 4) and the coupled model (p = 3) are stable too, with leftover correlations of the
# same size (the largest 0.17). Giving the model the observed atmosphere raises the in-sample R² of SST from 0.9959 to
# 0.9968 and that of `zos` from 0.9933 to 0.9944: little, as expected of a one-step measure. In the coupled model the
# atmospheric PCs are much less predictable one day ahead (R² 0.88 for `10u` and 0.94 for `2t`; persistence alone
# gives 0.76 and 0.87).
#
# **A first look.** The correlation between the Niño 3.4 averages of SST and of each atmospheric field,
# with the atmosphere shifted by k days: a peak at k > 0 means that the atmosphere follows SST, at k < 0
# that it precedes it. Correlations of averages over a region are only a hint: the tests below use all
# the PCs.

# %%
shifts = np.arange(-60, 61)
sst34 = fields["SST"]["nino34"][:train_end]
fig, ax = plt.subplots(figsize=(8, 3))
for name in ("10u", "2t"):
  other = fields[name]["nino34"][:train_end]
  lead_lag = pd.Series([sst34.corr(other.shift(-k)) for k in shifts], index=shifts)  # corr(SST(t), x(t + k))
  best = lead_lag.abs().idxmax()
  ax.plot(shifts, lead_lag, label=f"{name}: largest |r| = {abs(lead_lag[best]):.2f} at k = {best}")
ax.axvline(0, color="grey", lw=0.8)
ax.axhline(0, color="grey", lw=0.8)
ax.set(
  xlabel="k (days): atmosphere later than SST →",
  ylabel="correlation",
  title="SST(t) and the atmosphere at t + k, Niño 3.4 averages, 1993-2022",
)
ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1, 0.5))
# %% [markdown]
# Over Niño 3.4, `2t` is almost a copy of SST (correlation 0.96), and peaks 3 days *after* it. The wind is
# correlated with SST at about 0.4, slightly more when it precedes SST (k = −5) than when it follows it.
# The curves are broad because the Niño 3.4 averages are dominated by ENSO, which changes over months.
#
# **How the tests work.** Both tests compare two regressions, one with and one without some variables,
# and ask whether the difference in fit is larger than chance would give.
#
# - The fit is measured by the covariance Σ of the residuals, through $\ln\det\Sigma$: the smaller, the
#   better the fit. Adding variables always lowers it a little, even if they are irrelevant.
# - The **likelihood-ratio statistic** is LR = T × (the decrease of $\ln\det\Sigma$ when the variables
#   are added). If the added variables are in truth irrelevant, LR follows a **χ² distribution** whose
#   number of **degrees of freedom** (df) is the number of added coefficients; its mean is df.
# - The **p-value** is the probability that irrelevant variables give an LR at least as large as the one
#   observed. A small p-value (say, below 0.05) means that the variables are relevant.
# - As with the Portmanteau test, LR grows with T: with T ≈ 11,000 days, even a minute effect gives a
#   p-value of 0. So we also report the **size** of the effect, as the share of the prediction error that
#   the added variables remove.
#
# **Strong exogeneity: Granger causality.** A block of variables *Granger-causes* another if its past
# improves the one-day-ahead prediction of the other, given the other's own past and that of all the
# remaining variables ([Granger, 1969](https://doi.org/10.2307/1912791)). The name is a convention: it
# means "helps predict", not "physically causes". For each direction, we compare the coupled model's
# regression of the caused PCs on the past p days of all PCs with the same regression without the causing
# PCs:
#
# $$\mathrm{LR} = T\,\left(\ln\det\Sigma_\text{without} - \ln\det\Sigma_\text{with}\right) \sim
# \chi^2(\text{caused PCs} \times \text{causing PCs} \times p).$$
#
# The size is the share of the one-day-ahead error variance of the caused PCs, left by all the other variables' past,
# that the causing PCs' past removes. statsmodels offers the equivalent Wald test
# ([`test_causality`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_causality.html)),
# but with 80 variables it builds matrices of tens of GB, so we write the regressions out.

# %%
p = coupled.k_ar
train_pcs = all_pcs[:train_end]
ocean_columns = list(ocean_pcs.columns)

# The regressors of the coupled model: a constant and the PCs of each of the previous p days.
past_days = [train_pcs.shift(lag).add_suffix(f" (t-{lag})") for lag in range(1, p + 1)]
regressors = pd.concat(past_days, axis=1).iloc[p:]
regressors.insert(0, "const", 1.0)
today = train_pcs.iloc[p:]


def residuals(targets, without=()):
  """Residuals of the least-squares regression of today's target PCs on the past p days of all PCs,
  leaving out the past of the PCs in `without`."""
  kept = [c for c in regressors.columns if c.rsplit(" (t-", 1)[0] not in without]
  coefficients = np.linalg.lstsq(regressors[kept].values, today[targets].values, rcond=None)[0]
  return today[targets].values - regressors[kept].values @ coefficients


def log_det_cov(e):
  """ln det of the covariance matrix of the columns of e."""
  return np.linalg.slogdet(np.cov(e.T))[1]


def granger(caused, causing):
  """Likelihood-ratio test that `causing` doesn't Granger-cause `caused`, and the size of the effect."""
  error_with = residuals(caused)
  error_without = residuals(caused, without=causing)
  lr = len(error_with) * (log_det_cov(error_without) - log_det_cov(error_with))
  df = len(caused) * len(causing) * p
  variance_with = error_with.var(axis=0).sum()
  variance_without = error_without.var(axis=0).sum()
  return {
    "LR": lr,
    "df": df,
    "p-value": stats.chi2.sf(lr, df),
    "error variance removed": (variance_without - variance_with) / variance_without,
  }


rows = {}
for name in ("10u", "2t"):
  atmosphere_columns = list(fields[name]["pcs"].columns)
  rows[f"{name} → ocean"] = granger(ocean_columns, atmosphere_columns)
  rows[f"ocean → {name}"] = granger(atmosphere_columns, ocean_columns)
granger_table = pd.DataFrame(rows).T
granger_table.style.format({"LR": "{:.0f}", "df": "{:.0f}", "p-value": "{:.1e}", "error variance removed": "{:.1%}"})

# %% [markdown]
# Every p-value is 0 to machine precision: in both directions, for both fields, the past of one block helps predict
# the other. So **neither `10u` nor `2t` is strongly exogenous**. The sizes differ: the wind's past removes 8.0% of
# the ocean's one-day-ahead error, and the ocean's past 4.3% of the wind's; for the air temperature the two are
# closer, 6.4% of the ocean's error against 5.6% of its own.
#
# **Weak exogeneity: simultaneity.** The residuals of the coupled model are the *shocks* of each day, the part of each
# variable not predictable from the past of all. If the shocks to the atmosphere are correlated with the same-day
# shocks to the ocean, then in the VARX the same-day x is correlated with the ocean's error e_t, the situation
# described above. We measure the share of the variance of each atmospheric field's shocks explained by the same-day
# ocean shocks (by least squares), and test it against zero with the likelihood-ratio test of independence of the two
# blocks, the analogue of statsmodels'
# [`test_inst_causality`](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_inst_causality.html):
#
# $$\mathrm{LR} = T\,\left(\ln\det\Sigma_{oo} + \ln\det\Sigma_{aa} - \ln\det\Sigma\right) \sim \chi^2(k_o k_a),$$
#
# where $\Sigma_{oo}$ and $\Sigma_{aa}$ are the covariances of the ocean and atmosphere shocks, Σ that of
# both together, and $k_o$, $k_a$ their numbers of PCs. A correlation has no direction: the test shows a
# same-day link, but not which side drives the other.

# %%
shocks = coupled.resid
ocean_shocks = shocks[ocean_columns].values
with_constant = np.column_stack([np.ones(len(ocean_shocks)), ocean_shocks])
rows = {}
for name in ("10u", "2t"):
  atmosphere_shocks = shocks[fields[name]["pcs"].columns].values
  coefficients = np.linalg.lstsq(with_constant, atmosphere_shocks, rcond=None)[0]
  unexplained = atmosphere_shocks - with_constant @ coefficients
  explained = 1 - unexplained.var(axis=0).sum() / atmosphere_shocks.var(axis=0).sum()
  both_blocks = np.column_stack([atmosphere_shocks, ocean_shocks])
  lr = len(shocks) * (log_det_cov(atmosphere_shocks) + log_det_cov(ocean_shocks) - log_det_cov(both_blocks))
  df = atmosphere_shocks.shape[1] * ocean_shocks.shape[1]
  rows[name] = {
    "LR": lr,
    "df": df,
    "p-value": stats.chi2.sf(lr, df),
    "share of the shocks explained by same-day ocean shocks": explained,
  }
pd.DataFrame(rows).T.style.format(
  {
    "LR": "{:.0f}",
    "df": "{:.0f}",
    "p-value": "{:.1e}",
    "share of the shocks explained by same-day ocean shocks": "{:.1%}",
  }
)

# %% [markdown]
# Both tests reject independence (p = 0): 14.4% of the variance of the wind's shocks, and 11.2% of that of the air
# temperature's, go with same-day ocean shocks. So neither field is weakly exogenous: in the VARX, B₀ mixes the two
# directions. The test can't tell which side drives the same-day link.
#
# ## 7. A reconstruction with the future atmosphere
#
# A reconstruction is computed after the fact, when the atmosphere is known on every day, including the
# days after the one being reconstructed. Nothing prevents giving the model the atmosphere of the next
# F days too:
#
# $$y_t = c + A_1 y_{t-1} + \dots + A_p y_{t-p} + B_{-F}\, x_{t+F} + \dots + B_{-1}\, x_{t+1} + B_0\, x_t +
# \dots + B_L\, x_{t-L} + e_t.$$
#
# statsmodels needs nothing new for this: future values are columns like the past ones, made by
# shifting the table the other way (`shift(-1)` puts tomorrow's value on today's row). The training days
# end on 31 December 2022 and the atmosphere continues after it, so x(t+F) exists on every training day.
# In the free run each day needs the atmosphere F days ahead, so the run stops F days before the end of
# the data. A forecast can't do this: the future atmosphere is unknown.
#
# We keep the forcing lag L chosen in section 5. For the number of future days F we first look at BIC,
# for F = 0 (the model of section 5), 1, 3 and 7, on the same days as before.
#
# **Sims's test for exogeneity.** Tomorrow's atmosphere can't act on today's ocean. So if the atmosphere
# were strictly exogenous, determined outside the system, its future values would carry no information
# on today's ocean beyond what its past and present values and the ocean's own past already carry, and
# their coefficients would be zero. They can differ from zero only if the future atmosphere depends on
# the present ocean (a feedback, as in section 6), or if both depend on something missing from the
# model. This is the idea of the test for exogeneity proposed by Sims (1972): regress the variable on
# the past, present and future values of the candidate exogenous variable, and test whether the
# coefficients of the future values are zero. If they are not, the candidate is not strictly exogenous.
# It looks for the same dependence as the Granger test of section 6, from the other side: Granger asks
# whether the ocean's past helps predict the atmosphere, Sims whether the atmosphere's future helps
# "predict" the ocean.
#
# Here the test is a likelihood-ratio test, as in section 6: we compare the model with the future values
# of a field with the same model (same order p, same days) without them. The size is the share of the
# ocean's one-day-ahead error variance that the future values remove.
#
# Seen this way, whatever the future atmosphere adds to the reconstruction is information on the ocean,
# carried by the atmosphere's response to it. The run becomes a *smoother*, an estimate that uses data
# from both sides of each day, and answers a different question from section 5: not what the
# atmosphere up to each day implies for the ocean, but what the whole atmospheric record implies.

# %%
lowest_bic_future = {0: lowest_bic[forcing_lag]}  # F = 0 is the model of section 5
best_order_future = {0: best_order[forcing_lag]}
candidates_future = {0: candidates[forcing_lag]}
for F in [1, 3, 7]:
  exog = lagged(atmosphere_pcs, forcing_lag, F)[first:train_end]
  candidates_future[F] = VAR(ocean_pcs[first:train_end], exog=exog)
  selection = candidates_future[F].select_order(maxlags=30)  # on the same days as in section 5
  lowest_bic_future[F] = min(selection.ics["bic"])
  best_order_future[F] = selection.bic
for F, bic in lowest_bic_future.items():
  print(f"future days F = {F}: lowest BIC {bic:.3f}, at order p = {best_order_future[F]}")

future_days = 1  # fixed, not chosen by BIC (see the comment below)
varx_future = candidates_future[future_days].fit(best_order_future[future_days])
print(f"used: F = {future_days}, L = {forcing_lag}, p = {varx_future.k_ar}")
print(pd.DataFrame({"reconstruction with the future atmosphere": diagnostics(varx_future)}).T.to_string())

# %% [markdown]
# BIC prefers F = 0, the model without the future: each future day adds 1,600 coefficients (the 40 forcing PCs in each
# of the 40 ocean equations), and the improvement of the fit doesn't pay for them (the lowest BIC is −1.93 for F = 0,
# −1.46 for F = 1, and higher for 3 and 7 days). We use F = 1 anyway, the smallest window, to see what the future
# atmosphere adds. The model is stable, and its diagnostics are like those of the model of section 5 (in-sample R² of
# SST 0.9968 for both).
#
# Sims's test, for the future values of each field and of both:

# %%
future_exog = lagged(atmosphere_pcs, forcing_lag, future_days)[first:train_end]


def future_columns(names):
  """The columns of future values (t+1, t+2, ...) of the fields in `names`."""
  return [c for c in future_exog.columns if c.split(" PC")[0] in names and "(t+" in c]


def sims_test(dropped):
  """Likelihood-ratio test that the columns `dropped` have zero coefficients in the reconstruction with
  the future atmosphere, and the share of the ocean's error variance they remove."""
  restricted = VAR(ocean_pcs[first:train_end], exog=future_exog.drop(columns=dropped)).fit(varx_future.k_ar)
  log_det_full = np.linalg.slogdet(np.asarray(varx_future.sigma_u_mle))[1]
  log_det_restricted = np.linalg.slogdet(np.asarray(restricted.sigma_u_mle))[1]
  lr = varx_future.nobs * (log_det_restricted - log_det_full)
  df = len(ocean_columns) * len(dropped)
  variance_full = varx_future.resid.var().sum()
  variance_restricted = restricted.resid.var().sum()
  return {
    "LR": lr,
    "df": df,
    "p-value": stats.chi2.sf(lr, df),
    "error variance removed": (variance_restricted - variance_full) / variance_restricted,
  }


sims_table = pd.DataFrame(
  {
    "future 10u": sims_test(future_columns(["10u"])),
    "future 2t": sims_test(future_columns(["2t"])),
    "future 10u and 2t": sims_test(future_columns(["10u", "2t"])),
  }
).T
sims_table.style.format({"LR": "{:.0f}", "df": "{:.0f}", "p-value": "{:.1e}", "error variance removed": "{:.1%}"})

# %% [markdown]
# Every p-value is 0: the future values of both fields have coefficients different from zero, so
# **neither `10u` nor `2t` is strictly exogenous**, as the Granger tests of section 6 found. The effect is
# small: tomorrow's wind removes 1.1% of the ocean's one-day-ahead error, tomorrow's air temperature 1.0%,
# and both together 2.2%. As with the Granger tests, the p-value says that the effect exists, the size that
# it is small; BIC, which weighs the size against the number of coefficients, judged it not worth
# including.
#
# The free run, from 31 December 2022 as before:

# %%
forcing_future = lagged(atmosphere_pcs, forcing_lag, future_days)[train_end + day :].dropna()  # stops F days early
start = ocean_pcs.loc[:train_end].values[-varx_future.k_ar :]
values = varx_future.forecast(start, steps=len(forcing_future), exog_future=forcing_future.values)
reconstruction_future = pd.DataFrame(values, index=forcing_future.index, columns=ocean_pcs.columns)

# %% [markdown]
# ## 8. Forecast vs reconstruction
#
# All models are scored on the same target days, for SST and `zos`.

# %%
models = [
  "forecast, SST only",
  "forecast, SST + zos",
  "reconstruction",
  "reconstruction with the future atmosphere",
  "persistence",
  "observed PCs",
]
both = ("SST", "zos")


def predicted_pcs(model, init):
  """PCs predicted by a model for the 365 days after init (not for persistence, which has no PCs)."""
  targets = pd.date_range(init + day, periods=H)
  if model == "forecast, SST only":
    return forecast(lim_sst, sst_pcs, init)
  if model == "forecast, SST + zos":
    return forecast(lim, ocean_pcs, init)
  if model == "reconstruction":
    return reconstruction.loc[targets]
  if model == "reconstruction with the future atmosphere":
    return reconstruction_future.loc[targets]
  if model == "observed PCs":
    return ocean_pcs.loc[targets]


# For each model and field, one row per initialization and one column per lead.
squared_error = {(m, n): np.full((len(inits), H), np.nan) for m in models for n in both}
squared_observed = {n: np.zeros((len(inits), H)) for n in both}
accs = {(m, n): np.full((len(inits), H), np.nan) for m in models for n in both}
for i, init in enumerate(inits):
  targets = test_days.get_indexer(pd.date_range(init + day, periods=H))
  assert (targets >= 0).all(), "some target days are beyond the data"
  for n in both:
    observed = fields[n]["test"][targets]
    squared_observed[n][i] = (weight * observed**2).sum(axis=1)
    for m in models:
      if m == "persistence":
        predicted = np.repeat(fields[n]["test"][[test_days.get_loc(init)]], H, axis=0)
      else:
        pcs = predicted_pcs(m, init)
        if f"{n} PC1" not in pcs.columns:  # the SST-only forecast has no zos
          continue
        predicted = to_field(pcs, n)
      squared_error[m, n][i] = (weight * (predicted - observed) ** 2).sum(axis=1)
      accs[m, n][i] = acc(predicted, observed)

skill = {(m, n): 1 - squared_error[m, n].sum(axis=0) / squared_observed[n].sum(axis=0) for m in models for n in both}
mean_acc = {(m, n): accs[m, n].mean(axis=0) for m in models for n in both}
for title, values in [("Skill over the domain", skill), ("ACC over the domain", mean_acc)]:
  table = pd.DataFrame(
    {(n, f"{L} d"): [values[m, n][L - 1] for m in models] for n in both for L in report}, index=models
  )
  print(f"{title}, by lead:\n{table.round(2).to_string()}\n")

# %%
styles = {
  "forecast, SST only": ("C0", ":"),
  "forecast, SST + zos": ("C0", "-"),
  "reconstruction": ("C1", "-"),
  "reconstruction with the future atmosphere": ("C2", "-"),
  "persistence": ("grey", "-"),
  "observed PCs": ("black", "--"),
}
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
for row, (title, values) in enumerate([("skill over the domain", skill), ("ACC over the domain", mean_acc)]):
  for col, n in enumerate(both):
    ax = axes[row, col]
    for m, (color, linestyle) in styles.items():
      if not np.isnan(values[m, n]).all():
        ax.plot(leads, values[m, n], color=color, ls=linestyle, label=m)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(title=f"{n}: {title}", ylim=(-0.5, 1))
axes[1, 0].set_xlabel("lead (days)")
axes[1, 1].set_xlabel("lead (days)")
axes[1, 0].legend(fontsize="small", loc="lower left", ncols=2)
# %% [markdown]
# - **Forecasts** lose skill with the lead: the SST-only model reaches 0.37 at 90 days and 0.22 at 180. Adding the PCs
#   of sea surface height doesn't help the SST forecasts (0.31 and 0.14). For `zos`, the skill is 0.25 at 90 days.
# - **Persistence** is the best forecast for about three weeks, and worse than climatology after two to
#   three months.
# - **The reconstruction** doesn't depend on the lead, because the observed atmosphere keeps driving it. For SST its
#   skill is about 0.54 (ACC 0.72) over most of the year, better than the forecasts after two to three weeks and close
#   to the ceiling of the observed PCs (0.63). For `zos` it is 0.21-0.27 over the first six months (ACC 0.42-0.50),
#   far below the ceiling (0.48), and better than the forecast only after about three months. The reconstruction is
#   driven by the observed `2t`, which depends on the ocean (section 6): section 9 discusses what this means for these
#   scores.
# - **The reconstruction with the future atmosphere** is almost the same: SST skill 0.54-0.55 against 0.54, and 0.01
#   more for `zos`. The day ahead of the atmosphere adds little to what its present and past already give.
# - **The observed PCs** reach 0.63 for SST and 0.48 for `zos`, and decline at long leads (below).
#
# The daily wiggles of the curves come from having only 19 start dates.
#
# **Why do the observed PCs lose skill with the lead?** They describe the observed field with 20 PCs per
# field, without any model, so their error doesn't depend on the lead. But the skill at lead h is computed
# on different days for different h: on the target days init + h, which run from January 2023 to June 2024
# at lead 1, and from January 2024 to June 2025 at lead 365. The figure below shows, day by day, the skill
# of the observed PCs (top) and its two terms (bottom): the error left by the PCs, and the size of the
# observed anomalies, as in the formula of section 3 for a single day.

# %%
# The observed PCs on each day of the scored period: their error (what the 20 PCs per field leave out),
# the observed anomalies, and their skill, the share of the day's observed anomalies they describe.
calendar = pd.date_range(inits[0] + day, inits[-1] + H * day)
rows = test_days.get_indexer(calendar)
fig, axes = plt.subplots(2, 2, figsize=(13, 6), sharex=True, layout="constrained")
for col, n in enumerate(both):
  observed = fields[n]["test"][rows]
  described = to_field(ocean_pcs.loc[calendar], n)
  truncation_error = pd.Series((weight * (described - observed) ** 2).sum(axis=1), index=calendar)
  observed_size = pd.Series((weight * observed**2).sum(axis=1), index=calendar)
  daily_skill = 1 - truncation_error / observed_size
  growth = truncation_error["2025-01":"2025-03"].mean() / truncation_error["2023-01":"2023-03"].mean() - 1
  print(
    f"{n}: correlation of the daily skill with the size of the anomalies {daily_skill.corr(observed_size):.2f}; error "
    f"of the observed PCs in early 2025 against early 2023 {growth:+.0%}"
  )

  top, bottom = axes[0, col], axes[1, col]
  top.plot(daily_skill, color="black", lw=0.8)
  for k, h in enumerate([1, 180, 365]):
    # The target days averaged at lead h, and their average skill.
    window = daily_skill[inits[0] + h * day : inits[-1] + h * day]
    y = -0.08 - 0.12 * k  # below the curve, which stays above 0
    top.plot([window.index[0], window.index[-1]], [y, y], color=f"C{k}", lw=4)
    top.text(
      window.index[len(window) // 2],
      y + 0.035,
      f"target days at lead {h}: mean skill {window.mean():.2f}",
      ha="center",
      fontsize="small",
    )
  top.axhline(0, color="grey", lw=0.5)
  top.set(title=f"{n}: skill of the observed PCs, day by day", ylim=(-0.4, 1), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])

  bottom.plot(observed_size, color="C0", lw=0.8, label="observed anomalies, Σ w o²")
  bottom.plot(truncation_error, color="C3", lw=0.8, label="error of the observed PCs, Σ w (f − o)²")
  bottom.set(title=f"{n}: the two terms of the skill", ylim=(0, 1.3 * observed_size.max()))
  bottom.legend(fontsize="small", loc="upper left")
  bottom.tick_params(axis="x", labelrotation=30)

# %% [markdown]
# The error of the observed PCs (red) changes less: between early 2023 and early 2025 it grows by 17% for `zos`, and
# by 49% for SST, in a peak of a few months. The observed anomalies (blue) change much more: they roughly double
# during El Niño, in late 2023, and decrease after it. During El Niño the anomalies grow but the error doesn't, so the
# additional anomalies are almost all in the patterns that the PCs describe. The daily skill follows the size of the
# anomalies (correlation 0.83 for SST and 0.90 for `zos`, over these days).
#
# At long leads the target days fall in the quieter months after El Niño, and the skill is lower: for SST, 0.62 on
# average over the target days of lead 1, 0.61 at lead 180, and 0.51 at lead 365. The curves of the models contain the
# same calendar effect: part of their decline with the lead comes from the target days, not from the lead itself.
#
# **The Oceanic Niño Index.** The
# [ONI](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php) is the 3-month
# running mean of the monthly SST anomaly averaged over Niño 3.4, in °C; El Niño conditions are declared
# when it stays above +0.5 °C for five overlapping seasons, La Niña below −0.5 °C. Our models predict the
# whole domain, so their SST can be turned into an ONI:
#
# 1. multiply the z of the Niño 3.4 cells by their standard deviations: anomalies in °C;
# 2. average over the box (weighted by sea area) and join to the observed daily anomalies up to the
#    initialization date (for the reconstruction, up to 31 December 2022);
# 3. take monthly means and their 3-month centred running mean.
#
# The observed ONI follows the same steps on ARCO-OCEAN's anomalies. It won't match NOAA's values exactly: NOAA uses
# another SST dataset (ERSST v5) and 30-year base periods that move every 5 years, while these anomalies are departures
# from a normal with a trend fitted on 1993-2022.


# %%
def box_celsius(values, days):
  """Niño 3.4 average anomaly in °C from z at the kept cells, shaped (days, cells)."""
  return pd.Series((values[:, nino34] * fields["SST"]["std"][nino34]) @ w34, index=pd.DatetimeIndex(days))


def oni(daily_box_anomaly):
  """3-month centred running mean of monthly means, of complete months only."""
  monthly = daily_box_anomaly.resample("MS").mean()
  complete = daily_box_anomaly.resample("MS").count() == monthly.index.days_in_month
  return monthly[complete].rolling(3, center=True).mean()


observed_box = box_celsius(fields["SST"]["test"], test_days)
observed_oni = oni(observed_box)

forecast_oni = {}
for init in inits:
  # Forecast to the end of the 12th month after init: 365 or 366 days, depending on Feb 29.
  days = pd.date_range(init + day, init + pd.offsets.MonthEnd(12))
  predicted = box_celsius(to_field(forecast(lim, ocean_pcs, init, steps=len(days)), "SST"), days)
  forecast_oni[init] = oni(pd.concat([observed_box[:init], predicted]))[init + day :].dropna()

reconstruction_oni = {}
for name, run in [
  ("reconstruction", reconstruction),
  ("reconstruction with the future atmosphere", reconstruction_future),
]:
  reconstructed_box = box_celsius(to_field(run, "SST"), run.index)
  reconstruction_oni[name] = oni(pd.concat([observed_box[:train_end], reconstructed_box]))[train_end + day :].dropna()

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True, layout="constrained")
for ax in axes:
  ax.plot(observed_oni["2022-01":], color="k", lw=2.5, label="observed (ARCO-OCEAN)")
  ax.axhspan(-0.5, 0.5, color="grey", alpha=0.15, lw=0)
  ax.axhline(0, color="grey", lw=0.5)
  ax.tick_params(axis="x", labelrotation=30)
for k, init in enumerate(plume_inits):
  axes[0].plot(forecast_oni[init], color=f"C{k}", lw=1.5, marker="o", ms=3, label=f"forecast from {init:%Y-%m-%d}")
for name, series in reconstruction_oni.items():
  axes[1].plot(series, color=styles[name][0], lw=1.5, marker="o", ms=3, label=name)
axes[0].set(title="ONI: forecasts (SST + zos)", ylabel="°C")
axes[1].set(title="ONI: reconstructions", ylim=(-1.1, 3.5))
for ax in axes:
  ax.legend(fontsize="small", loc="upper right")

# %% [markdown]
# The peak of the event, observed, in the reconstructions and in each forecast that starts before it:


# %%
def peak(series):
  window = series["2023-01":"2024-12"]
  return {"peak (°C)": round(window.max(), 2), "month of the peak": f"{window.idxmax():%Y-%m}"}


observed_peak_month = observed_oni["2023-01":"2024-12"].idxmax()
peaks = {"observed": peak(observed_oni)}
for name, series in reconstruction_oni.items():
  peaks[name] = peak(series)
for init, series in forecast_oni.items():
  if init < observed_peak_month:  # only these can forecast the peak
    peaks[f"forecast from {init:%Y-%m-%d}"] = peak(series)
print(pd.DataFrame(peaks).T.to_string())

# %% [markdown]
# At 1°, ARCO-OCEAN's ONI peaked at 2.10 °C in December 2023. The forecasts saw the event late: those from the first
# months of 2023 expected a weak warming, peaking at about 0.5-0.9 °C, and its strength appears only in the forecasts
# from the end of August on (1.5-1.8 °C). Forecasts relax towards climatology, so those made before the peak put it up
# to six months early.
#
# The reconstruction follows the whole event, with the peak in the right month at 1.61 °C, 77% of the observed peak
# (1.68 °C with the future atmosphere, a month earlier). It also follows the slightly negative anomalies of 2024-25
# and the warming of 2026.
#
# And the maps at the peak of the event, on 15 December 2023: observed, forecast from 30 April 2023
# (229 days ahead), and reconstructed, without and with the future atmosphere.

# %%
peak_day, init = pd.Timestamp("2023-12-15"), pd.Timestamp("2023-04-30")
peak_forecast = forecast(lim, ocean_pcs, init).loc[[peak_day]]
maps = {
  "observed": {n: fields[n]["test"][test_days.get_loc(peak_day)] for n in both},
  f"forecast from {init:%Y-%m-%d}": {n: to_field(peak_forecast, n)[0] for n in both},
  "reconstruction": {n: to_field(reconstruction.loc[[peak_day]], n)[0] for n in both},
  "reconstruction with the future atmosphere": {n: to_field(reconstruction_future.loc[[peak_day]], n)[0] for n in both},
}
fig, axes = plt.subplots(len(maps), 2, figsize=(15, 8), sharex=True, sharey=True, layout="constrained")
for col, n in enumerate(both):
  for row, (title, values) in enumerate(maps.items()):
    mesh = axes[row, col].pcolormesh(lon, lat, to_map(values[n]), cmap="RdBu_r", vmin=-3, vmax=3)
    axes[row, col].set(title=f"{n}, {title}", aspect="equal")
  fig.colorbar(mesh, ax=axes[:, col], shrink=0.6, label="z")

# %% [markdown]
# **Do the reconstructions keep the right variability?** A model driven for years without ocean
# observations could drift, or damp the anomalies. The ratio of the standard deviation of each
# reconstruction to the observed one, over its whole free run, averaged over the domain (1 is right):

# %%
ratios = {}
for name, run in [
  ("reconstruction", reconstruction),
  ("reconstruction with the future atmosphere", reconstruction_future),
]:
  run_days = test_days.get_indexer(run.index)
  assert (run_days >= 0).all()
  ratios[name] = {}
  for n in both:
    reconstructed_std = to_field(run, n).std(axis=0)
    observed_std = fields[n]["test"][run_days].std(axis=0)
    ratios[name][n] = np.average(reconstructed_std / observed_std, weights=weight)
pd.DataFrame(ratios).T.round(2)

# %% [markdown]
# The reconstruction keeps 64% of the observed variability of SST and 52% of that of `zos` (66% and 50% with the
# future atmosphere). A linear model driven by inputs that only partly determine the ocean predicts their expected
# value, which is smoother than reality. The maps show this: at the peak of El Niño, the reconstruction has the
# large-scale patterns of the observed fields, but not their small-scale structure.
#
# **What this shows.**
#
# - The **forecast and the reconstruction are the same equation**, with and without the B terms: a
#   forecast is what is left of a reconstruction when the future atmosphere is replaced by its average.
# - Driven by the observed atmosphere, the reconstruction of SST comes close to the ceiling set by the
#   20 PCs (0.54 against 0.63), and that of `zos` doesn't (0.23 against 0.48 at 90 days).
# - A real **ocean reanalysis** differs in two ways: its ocean model turns the atmosphere into fluxes of
#   heat, water and momentum, and it assimilates ocean observations, so it is never a free run like ours.
# - This PCA + VARX is a **linear baseline** for an emulator with the same inputs and outputs on the same
#   grid.
#
# ## 9. Why the air temperature fails as a forcing
#
# Section 6 showed that neither atmospheric field is exogenous, but the air temperature depends on the
# ocean more than the wind does:
#
# - the ocean's past removes 5.6% of the one-day-ahead error of `2t`, nearly as much as the past of `2t` removes of
#   the ocean's (6.4%); for the wind it is half as much (4.3% against 8.0%);
# - 11.2% of the shocks to `2t` go with same-day ocean shocks;
# - over Niño 3.4, `2t` follows SST with a correlation of 0.96, peaking 3 days after it.
#
# This dependence is partly built into the data. ERA5 is an atmospheric reanalysis: its model runs over
# sea surface temperatures given to it from observational analyses
# ([Hersbach et al., 2020](https://doi.org/10.1002/qj.3803)), so the air temperature over the sea in ERA5
# is tied to the observed SST.
#
# One more number: the VARX uses today's and yesterday's forcing (L = 1) and the past p = 4 days of the
# ocean. The share of the variance of today's forcing PCs already explained by those past ocean days:


# %%
def explained_by_past_ocean(name):
  """Share of the variance of today's PCs of a field explained by the past p days of the ocean PCs,
  with p the order of the reconstruction: the regressors of the VARX that carry the ocean's memory."""
  order = varx.k_ar
  past = [ocean_pcs.shift(lag) for lag in range(1, order + 1)]
  data = pd.concat([fields[name]["pcs"]] + past, axis=1)[:train_end].dropna()
  target = data[fields[name]["pcs"].columns].values
  predictors = np.column_stack([np.ones(len(data)), data.drop(columns=fields[name]["pcs"].columns).values])
  coefficients = np.linalg.lstsq(predictors, target, rcond=None)[0]
  unexplained = target - predictors @ coefficients
  return 1 - unexplained.var(axis=0).sum() / target.var(axis=0).sum()


pd.Series(
  {name: explained_by_past_ocean(name) for name in ("10u", "2t")}, name="today's PCs explained by the past ocean"
).round(2)

# %% [markdown]
# The past four days of the ocean explain 69% of the variance of today's `2t` PCs, against 42% of that of
# the wind. What follows:
#
# 1. **The coefficients on `2t` are a prediction, not an effect.** Least squares finds the combination of
#    inputs that best predicts the ocean one day ahead. Since `2t` largely follows the ocean, its
#    coefficients describe how the ocean can be predicted from the air above it, not how the air acts on
#    the ocean; and, as `2t` and the ocean's past share most of their information, how the prediction is
#    split between them is poorly determined.
# 2. **The free run is not driven by the atmosphere alone.** In a free run the model's ocean drifts away
#    from the true ocean, while the observed `2t` keeps following the true ocean. Feeding it to the model
#    feeds it information about the true ocean, through a proxy. So the scores of the reconstruction in
#    section 8 are those of a model that receives indirect observations of the ocean, not of one driven by
#    the atmosphere only. This notebook doesn't measure how large that contribution is.
# 3. **The in-sample diagnostics can't see this.** R² measures the one-day-ahead fit, which a variable
#    that follows the ocean improves as much as a true forcing would.
# 4. **The coefficients need not transfer.** They describe the relation between `2t` and the ocean in
#    ERA5 and GLORYS12. With `2t` from another source, such as a climate model in which the air responds
#    to the model's own SST, the relation is different, and so is what the coefficients mean.
#
# The wind isn't strictly exogenous either (42% of today's `10u` explained by the past ocean, 14% of its
# shocks linked to same-day ocean shocks), but its dependence runs mainly from the wind to the ocean.
#
# **Treating `2t` as an observation of the ocean.** If `2t` carries information about the ocean, the
# cleaner way to use it is to say so: to treat it as an *observation* of the ocean rather than as a
# forcing. A **state-space model** does this by separating two things that the VARX mixes, how the
# ocean evolves and what we observe of it:
#
# - the **state equation** describes the evolution of the ocean PCs $y_t$, driven by the wind $u_t$ only
#   (written with one past day for brevity; with p days, the state includes the previous p − 1 days, as
#   in section 4):
#
#   $$y_t = c + A\,y_{t-1} + B\,u_t + w_t,$$
#
#   where $w_t$ is the model error, with covariance Q;
# - the **observation equation** describes the air temperature PCs $a_t$ as a noisy image of the
#   same day's ocean:
#
#   $$a_t = d + H\,y_t + v_t,$$
#
#   where $v_t$ is the observation error, the part of `2t` not determined by the ocean, with
#   covariance R. The matrices H and R could be estimated by regressing the `2t` PCs on the same-day
#   ocean PCs over the training days.
#
# The **Kalman filter** estimates the ocean day by day, alternating two steps:
#
# 1. **Predict.** From the estimate of yesterday's ocean, $\hat y_{t-1}$, with error covariance
#    $P_{t-1}$, the state equation gives a prediction for today, $\hat y_{t|t-1} = c + A\,\hat y_{t-1} +
#    B\,u_t$, whose error covariance $P_{t|t-1} = A\,P_{t-1}A^\top + Q$ is larger: the uncertainty grows by
#    the model error.
# 2. **Update.** When today's `2t` is known, compare it with what the prediction implies: the
#    difference $a_t - (d + H\,\hat y_{t|t-1})$ is the *innovation*, the new information. Then correct the
#    prediction by a share of it,
#
#    $$\hat y_t = \hat y_{t|t-1} + K_t\,\bigl(a_t - d - H\,\hat y_{t|t-1}\bigr), \qquad
#    K_t = P_{t|t-1} H^\top \left(H P_{t|t-1} H^\top + R\right)^{-1},$$
#
#    and the uncertainty shrinks to $P_t = (I - K_t H)\,P_{t|t-1}$. The *Kalman gain* $K_t$ weighs the
#    two sources of information by their uncertainties: when the observation is precise (R small)
#    compared with the prediction (P large), the estimate moves close to what the observation implies;
#    when it is noisy, the estimate stays close to the prediction.
#
# This is **data assimilation**, the method by which reanalyses such as GLORYS12 and ERA5 combine a model
# with observations. The VARX driven by the observed `2t` does something similar implicitly: the observed
# `2t` pulls the model's ocean towards the true one, but with weights fitted for the one-day-ahead
# prediction and with no account of the errors. The state-space model states the role of `2t` openly,
# as information about the ocean, and gives the uncertainty of the estimated ocean, $P_t$, day by day.
# statsmodels has the tools to build and estimate such models
# ([`statsmodels.tsa.statespace`](https://www.statsmodels.org/stable/statespace.html)); we don't
# implement one here.
#
# ## 10. Limitations
#
# - **Linear models with constant coefficients:** no nonlinearity, and no seasonal changes of the
#   dynamics.
# - **Daily data at 1°:** unlike the 3-month means on a 4° × 10° grid of Penland & Sardeshmukh, daily
#   fields contain much small-scale variability. 20 PCs per field describe 46-57% of it, and the observed
#   PCs show the cost.
# - **Short forcing lags:** delayed responses to the atmosphere must go through the ocean PCs.
# - **Long iterated runs:** a forecast 365 days ahead chains 365 one-day steps, and the errors add up.
# - **Straight trends:** the climatology and its trend are fitted on 30 years and extrapolated to the test years.
# - **The forcings are not exogenous:** `2t` depends on the ocean, partly by the construction of ERA5, and
#   the wind is not strictly exogenous either.
# - **A small test:** 19 forecasts and one free run through one El Niño give indicative scores, not
#   precise ones; the scores also depend on the calendar of the target days. No uncertainty intervals are
#   shown.
