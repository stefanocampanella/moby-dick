# The training curriculum

One run trains on a single step first, then on more and more autoregressive steps, as GraphCast's. `production_run.toml` has:

```toml
training_steps = 45_000
# 1 until first_step, then 2, and one more every `every` training steps, up to up_to.
autoregressive_steps = { first_step = 40_000, every = 1000, up_to = 6 }
```

The learning rate has its own schedule, which reaches its final value at `first_step` (`decay_steps = 40_000`). The final model
is the checkpoint with the lowest loss over the 10-day rollouts (`checkpoints.best_metric = "rollout_loss"`, required: the best one
on one step is likely one from before the curriculum).

## GraphCast's schedule

[Lam et al. (2022)](https://arxiv.org/abs/2212.12794), supplement, section 4.5:

| Phase | Updates | Autoregressive steps | Learning rate |
|---|---|---|---|
| 1 | 1,000 | 1 | 0 to 1e-3, linear |
| 2 | 299,000 | 1 | down to 0, half cosine |
| 3 | 11,000 | 2 to 12, one more every 1,000 updates | 3e-7 |

The authors give [two weeks out of four](https://github.com/google-deepmind/weathernext/issues/77#issuecomment-2232876898), later
[11 days](https://github.com/google-deepmind/weathernext/issues/99#issuecomment-2427266247), for the last phase. That is 77,000
autoregressive steps against 300,000 updates on one: each took 2.5 to 4 times as long, on devices of 32 GB with heavy gradient
checkpointing. Ours take 1.2 times, so their time does not carry over; the share of steps (26 %) does better.

## Why 6 steps, 1,000 updates each

- **Steps:** decided with the maintainer on 29 Dec 2026, from the measurements below: more steps still gain, but beyond 6 mostly by
  smoothing. GraphCast trains on 3 days for forecasts of 10; the first choice, 4 steps, was the upper end of that ratio, which has no
  physical basis.
- **Updates:** GraphCast's share of steps gives about 1,100 for each number of steps. With a batch of 32, 1,000 updates are 3.3
  passes over the training days, against 0.6 in GraphCast.
- **Cost:** 1.2 × (2 + 3 + 4 + 5 + 6) × 1,000 = 24,000 updates on one step, +60 % of the 40,000 (+27 % with 4 steps).
- **Choice of the model:** the 10-day error alone. It rewards smooth forecasts: see "How much is smoothing".

## Measured at 1°

27 Dec 2026: 120 km × 8 with the interpolating decoder, continued from a model trained on one step for 5,000 updates of 32 windows. 500
updates for each number of steps, one seed. The loss over the 10-day rollouts (32 windows), and that of their first and last day:

| Run | Learning rate | 10 days | First day | Last day |
|---|---|---|---|---|
| The model before | | 0.7051 | 0.0477 | 1.505 |
| 500 more updates on 1 step | 3e-5 | 0.7058 | 0.0476 | 1.506 |
| 2 steps | 3e-7 | 0.6967 | 0.0478 | 1.482 |
| 2 steps | 3e-6 | 0.6893 | 0.0479 | 1.464 |
| 2 steps | 3e-5 | 0.6848 (−2.9 %) | 0.0480 | 1.454 |
| then 3 steps | 3e-5 | 0.6689 (−5.1 %) | 0.0485 | 1.413 |
| then 4 steps | 3e-5 | 0.6583 (−6.6 %) | 0.0489 | 1.384 |
| then 5 steps | 3e-5 | 0.6498 (−7.8 %) | 0.0494 | 1.360 |
| then 6 steps | 3e-5 | 0.6454 (−8.5 %) | 0.0498 | 1.346 |

- **The gain comes from the autoregressive steps:** as many updates on one step change nothing.
- **Learning rate:** 3e-5, in `production_run.toml`. Higher ones are no better on 2 steps: after 250 and 500 updates 0.6846 and 0.6848 with 3e-5,
  0.6830 and 0.6870 with 1e-4, 0.6892 and 0.6952 with 3e-4. 1e-5 ties with it (next section).
- **Updates:** at 3e-5 the loss on 2 steps is as low after 250 updates as after 500. With more steps the second 250 still gain 0.2 to 0.4 %.
- **Number of steps:** each one gains less (−2.9, −2.3, −1.6, −1.3 and −0.7 %) and costs more, and the first day gets worse: +2.6 % with 4
  steps, +4.4 % with 6.

### After a longer one-step training

2 Jan 2027: the same 500 updates on each of 2, 3 and 4 steps, from the best model of 20,000 updates (`docs/optimizer.md`; two input days as
changes, clipping at 32). One seed, 64 windows; the filter is explained below:

| Learning rate | 10 days (95 %) | After the filter | First day | Last day |
|---|---|---|---|---|
| The model before | 0.4136 | 0.4029 | | |
| 3e-5 | −12.1 % (−12.3 to −11.9) | −10.9 % | +5.2 % | −13.8 % |
| 1e-5 | −12.1 % (−12.3 to −11.9) | −10.8 % | +3.9 % | −14.2 % |

- **The two rates tie** over the 10 days (−0.02 %, −0.11 to +0.07). 1e-5 is 1.3 % better on the first day, 3e-5 0.1 % better after the filter: 3e-5 stays.
- **The gain is larger than after 5,000 updates** (−7.3 % with 4 steps there), and less of it is smoothing.

### How much is smoothing

A forecast that loses small scales has a lower squared error without knowing more. To tell the two apart, the forecasts were split into 5
bands of wavelength (limits at 400, 800, 1,600 and 3,200 km), and each band multiplied by the factor that minimizes its error, fitted on
other windows. The gain left after this filter is not smoothing. Changes against the model before the curriculum, 28 Dec 2026, 64 windows:

| Steps, updates in all | 10 days | 10 days after the filter | First day |
|---|---|---|---|
| 4, 7,500 | −7.3 % | −4.9 % | +2.9 % |
| 6, 7,500 | −8.5 % | −5.5 % | +4.5 % |
| 6, 8,500 | −8.7 % | −5.8 % | +5.0 % |
| 8, 8,500 | −9.4 % | −6.0 % | +6.4 % |

- **About a third of the gain is smoothing;** the rest is skill: the forecasts also correlate better with the truth at every scale.
- **8 steps add little to 6:** at equal updates 0.7 % on the loss, but 0.2 % after the filter, for a worse first day.
- **Learning rate of the last phase:** lowering it from 3e-5 to 3e-7 over 1,000 updates changes nothing (−7.3 and −4.9 % both).
- **Limits:** one seed, and a grid that does not resolve eddies: at 0.25° the smoothing may cost more.

## How it runs

- The number of steps is computed from the training step, never stored: a resumed run cannot disagree with its checkpoint.
- Where it changes, the loop opens windows of the new length, in an order of their own, and compiles the step again. Parameters
  and optimizer state carry over.
- Resuming restores the position in the data only within a phase; after the last step of a phase the next one starts its own.
- A run too short for its curriculum is refused at the start.
- Rollouts that diverge rank last: a bad phase costs time, not the model.
- The training loss is the mean over the steps, so it jumps at each change; compare the validation losses.

## Left to the user

- **Memory:** plan for the last phase. From 1 step to 4 it grows by 1 GiB on the device at 1°, but by 9–12 GiB at 0.25° (50 km × 16;
  63 to 74 GiB with the settings of `production_run.toml` until 31 Dec 2026). 6 steps were not measured there: at the rate from 2 to 4 steps, about 78 GiB,
  close to what a device of 96 GB leaves. The windows in host memory grow from 2 days to 7. If a phase runs out of
  memory, the checkpoint before it is kept: continue with `policy.offload_step_inputs=true`.
- **Time limits:** at the limit a run saves and exits with status 75, to be continued with `--continue`. The launchers do not
  queue it again by themselves.
