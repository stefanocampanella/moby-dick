# The training curriculum

One run trains on a single step first, then on more and more autoregressive steps, as GraphCast's. `production_run.toml` has:

```toml
training_steps = 43_000
# 1 until first_step, then 2, and one more every `every` training steps, up to up_to.
autoregressive_steps = { first_step = 40_000, every = 1000, up_to = 4 }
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

## Why 4 steps, 1,000 updates each

Decided with the maintainer on 25 Dec 2026, before any measurement of skill:

- **Steps:** GraphCast trains on 3 days for forecasts of 10; the same ratio gives 3 steps of a day, and 4 are its upper end. The
  ratio has no physical basis: more steps teach the model its own errors, more days smooth the forecasts, less in the ocean than
  in the atmosphere, as eddies live for weeks and the atmosphere is given.
- **Updates:** GraphCast's share of steps gives about 1,100 for each number of steps. With a batch of 32, 1,000 updates are 3.3
  passes over the training days, against 0.6 in GraphCast.
- **Cost:** 1.2 × (2 + 3 + 4) × 1,000 = 10,800 updates on one step, +27 % of the 40,000.
- **Choice of the model:** the 10-day error alone. It rewards smooth forecasts; the variance they lose is not checked.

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
- **Learning rate:** 3e-5, in `production_run.toml`. It is the highest tested, so a higher one may do better.
- **Updates:** at 3e-5 the loss on 2 steps is as low after 250 updates as after 500. With more steps the second 250 still gain 0.2 to 0.4 %.
- **Number of steps:** each one gains less (−2.9, −2.3, −1.6, −1.3 and −0.7 %) and costs more, and the first day gets worse: +2.6 % with 4
  steps, +4.4 % with 6. No saturation yet, but 4 stay the choice: the 10-day loss rewards smooth forecasts, and what they lose was not
  measured. This grid does not resolve eddies, so that needs 0.25°.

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
  63 to 74 GiB with the settings of `production_run.toml`). The windows in host memory grow from 2 days to 5. If a phase runs out of memory, the checkpoint before it is kept: continue with `policy.offload_step_inputs=true`.
- **Time limits:** at the limit a run saves and exits with status 75, to be continued with `--continue`. The launchers do not
  queue it again by themselves.
