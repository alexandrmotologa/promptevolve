# Statistical gating

Prompt optimization can easily overfit a small validation set. `promptevolve` guards against noise promotions in two ways: holdout isolation and paired hypothesis testing.

## Holdout isolation

Every dataset is split deterministically into `train`, `val`, and `holdout` partitions before generation 0 starts. Candidate mutations inspect `train` failures, elite selection ranks candidates on `val`, and the final comparison runs once on `holdout`.

## McNemar's paired test

On the `holdout` partition, `promptevolve` records per-item boolean outcomes for both baseline and evolved prompts:

- `n11`: items passed by both prompts.
- `n01`: items failed by baseline and passed by the evolved prompt (gains).
- `n10`: items passed by baseline and failed by the evolved prompt (regressions).
- `n00`: items failed by both prompts.

When the discordant count `n01 + n10` is at least 25, `stats.ComputeMcNemar` computes Edwards continuity-corrected chi-squared:

$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$

The p-value is evaluated using the chi-squared survival function with one degree of freedom (`math.Erfc(math.Sqrt(chi2 / 2))`). When `n01 + n10 < 25`, `promptevolve` computes the exact two-sided binomial p-value directly in log space via `math.Lgamma`.

Promotion requires both `p < alpha` (default `0.01`) and positive accuracy delta (`n01 > n10`). When `--require-gate` is enabled (the default), `github.CreatePullRequest` refuses to open a Pull Request if the gate fails.

## Paired bootstrap confidence interval

Alongside McNemar's test, `stats.PairedBootstrapCI` performs 2,000 paired resamples across holdout items to estimate the 99% confidence interval of accuracy delta and a one-sided bootstrap p-value.
