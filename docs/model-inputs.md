# The form of the model's inputs

How many days of the past the model is given, and in what form. Measured at 1° between 31 December 2026 and 1 January 2027. Since then the
training configurations give two days in the VECM form.

## The VECM form

With `normalization.input_differences = true` and the atmosphere among `task.input_variables`, the model is given the terms of a
[vector error correction model](https://en.wikipedia.org/wiki/Error_correction_model) with the atmosphere as an external driver. For today t and p days of input:

| Term | Given as | Normalized by |
|---|---|---|
| The state of the ocean and of the atmosphere | x(t) | mean and standard deviation |
| Their past daily changes | x(t) − x(t−1), …, x(t−p+2) − x(t−p+1) | root mean square daily change |
| The change of the atmosphere to come | f(t+1) − f(t) | root mean square daily change |

It predicts x(t+1) − x(t) over the same root mean square daily change, as before. Nothing is lost against the p states as they are: it is a linear
change of variables, which the first layer could learn. But two successive states differ by a small part of their standard deviation, so the change is the
small difference of two large inputs; here it has the scale of the others.

- Variables in `skip_names` and those without an input state (the solar radiation at the top, when it is a forcing only) stay as they were.
- With autoregressive steps the changes are taken again at each step, from the predictions.
- A forecast needs the atmosphere of the last p days too, not only the one to come.

As in `production_run.toml`:

```toml
[task]
input_variables = [..., "10u", "10v", "2d", "2t", "mslp", "ssrd", "strd", "tp", "tp_wet"]
input_duration = "2D"

[normalization]
input_differences = true
```

## Measured at 1°

One 120 km mesh with 8 steps, interpolating decoder, 5,000 updates of 32 windows, one seed. The loss over the same 64 forecasts of 10 days, driven by the
atmosphere of the reanalysis. Persistence: 1.1450. 95 % intervals over blocks of forecasts.

**Days of input**, as states, one-step training only:

| Days | 10-day loss | Against the row above |
|---|---|---|
| 1 | 0.6561 | |
| 2 | 0.5064 | −22.8 % |
| 3 | 0.4937 | −2.5 % |
| 4 | 0.4840 | −2.0 % |

**Form**, with 4 days of input. The multi-step phase continues the same training with 500 updates on each of 2, 3 and 4 autoregressive steps, at a learning rate of 3e-5:

| Form | One step only | After the multi-step phase | Day 1 | Day 3 | Day 5 | Day 10 |
|---|---|---|---|---|---|---|
| States | 0.4840 | 0.4325 | | | | |
| Differences of the ocean | 0.5014 (+3.6 %) | 0.4240 (−2.0 %, −2.1 to −1.8) | −8.9 % | −4.6 % | −2.7 % | −1.5 % |
| VECM | 0.4920 (+1.7 %) | 0.4188 (−3.2 %, −3.4 to −2.9) | −12.1 % | −7.0 % | −4.4 % | −2.2 % |

Changes are against the states, and by day after the multi-step phase.

**Days**, both in the VECM form, 2 against 4, trained in the same way:

| | 10-day loss | Day 1 | Day 3 | Day 5 | Day 10 |
|---|---|---|---|---|---|
| One step only | 0.4934 (+0.3 %, −0.3 to +1.0) | +9.9 % | +5.2 % | +2.2 % | −1.3 % |
| After the multi-step phase | 0.4196 (+0.2 %, −0.2 to +0.6) | +10.6 % | +5.0 % | +1.6 % | −0.9 % |

- **Two days are enough over 10 days**, the score that chooses the final model: a tie. Four are better in the first five days, two slightly at the end
  (−1.2 to −0.6 on day 10), with less smoothing of the small scales. `zos` gains 1.3 % with two days, the other variables change by 0.5 % or less.
- **With two days the VECM form is better already after one-step training**, by 2.6 % over two days as states, which were not trained on several steps.
- **The one-step training alone gives the opposite order.** The changes make the first day better and the tenth worse, until the model is trained on its own
  predictions. Forms of the input must be compared after the multi-step phase.
- **It is not smoothing:** after the best filter of each forecast, by wavelength, the differences are the same (−2.0 % and −3.2 %).
- **Against persistence** the VECM form has a loss 85 % lower on day 1, 57 % on day 10 and 63 % over the 10 days, and wins in each of the 64 forecasts on every day.
- **Not separated:** the VECM runs also see today's and the past atmosphere, the others only the one to come. Its 1.2 % over the differences of the ocean
  (−1.4 to −1.1) may come from the form or from those fields.
- **One seed.** Two seeds differed by about 0.2 % in other runs, without the multi-step phase.

## Memory at 0.25°

The production mesh (20 and 80 km, `[8, 8, 8]`), as in `docs/mesh-hierarchy.md`: planned by XLA for the 80–85 GiB that a GH200 leaves to a training.

| Values per edge | Autoregressive steps | 1 day (states) | 2 days (VECM) | 4 days (VECM) | 4 days, edge chunks |
|---|---|---|---|---|---|
| 512 | 1 | 57.2 GiB | 59.4 GiB | 61.5 GiB | 55.2 GiB |
| 512 | 4 | 68.0 GiB | | 84.6 GiB | 80.9 GiB |
| 512 | 6 | 72.3 GiB | 76.2 GiB | 92.0 GiB | 88.9 GiB |
| **256** | 1 | | 49.0 GiB | | |
| **256** | 6 | | **64.9 GiB** | 76.0 GiB | 70.7 GiB |

- **Two days fit with room to spare.** Four would fit too with 256 values per edge, if the first days of the forecast matter more.
- **Why the days cost so much:** the gradients keep the whole window of inputs of every autoregressive step, although successive windows share all but one day. Keeping
  each day once was tried and dropped: with a loop in place of the scan over the steps, 4 days and 4 steps take 124 GiB instead of 85. A hand-written backward pass
  would avoid that, at the price of code that is hard to maintain.
- **Host memory:** the days change the batch (2.6 GiB for 2 days and one step, 6.6 for 6 steps; 8.2 for 4 days and 6 steps), not the memory that offloading takes.
