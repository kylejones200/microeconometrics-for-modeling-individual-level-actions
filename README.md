# Microeconometrics for modeling individual level actions

Companion code for the Medium article
[Microeconometrics for modeling individual level actions](https://medium.com/@kyle-t-jones/microeconometrics-for-modeling-individual-level-actions-fa5905da7137)
(published 2025-01-20). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Five estimators for individual-level data, each on a small dataset:

- **Linear regression**: wages on years of education (OLS with an explicit intercept).
- **Panel fixed effects**: income on education with entity effects (`linearmodels.PanelOLS`).
- **Instrumental variables**: a simulation where unobserved ability raises both education and
  wages. OLS overstates the return to education; 2SLS with an instrument that shifts education
  but not ability recovers it.
- **Discrete choice**: a Logit of buy/not-buy on price and quality, simulated from a
  random-utility model.
- **Limited dependent variables**: a Tobit model for income left-censored at zero, estimated by
  maximum likelihood (`statsmodels.GenericLikelihoodModel`).

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m microeconometrics             # key numbers
uv run python -m microeconometrics --summaries # also print every model's summary table
uv run pytest -q
```

Options (defaults are the article's values): `--iv-seed`, `--iv-n-obs`, `--true-return`,
`--logit-seed`, `--logit-n-obs`, `--censoring-point`, `--tobit-maxiter`. All simulation and
estimation settings live in `src/microeconometrics/config.py`.

## Results

`uv run python -m microeconometrics` prints:

```
Linear regression (wages on education)
  const: -5.0000   education: 2.5000
Panel fixed effects (income on education)
  education: 3.3333
Instrumental variables (simulated)
  True return to education: 2.5
  OLS: 3.531   IV: 2.470
Logit (purchase on price and quality, simulated)
  const: 1.8511   price: -1.3016   quality: 0.6242
Tobit (income left-censored, on education)
  const: -61.0387   education: 6.8564   log_sigma: 0.5641
```

The same lines are saved in [`output.log`](output.log) (`--output-log` writes them elsewhere).

These equal the output of the article's code fences (checked by `tests/test_article_parity.py`).
The Tobit's `log_sigma` of 0.5641 is a standard deviation of exp(0.5641) = 1.758.

## Article section to code

| Article section | Data | Estimator |
|---|---|---|
| Linear Regression | `data.build_wage_sample` | `models.fit_wage_ols` |
| Panel Data Methods | `data.build_panel_sample` | `models.fit_panel_fixed_effects` |
| Instrumental Variables (IV) | `data.simulate_iv_data` | `models.fit_iv_2sls`, `models.compare_ols_and_iv` |
| Discrete Choice Models | `data.simulate_purchase_data` | `models.fit_purchase_logit` |
| Models for Limited Dependent Variables | `data.build_censored_income_sample` | `models.Tobit`, `models.fit_censored_income_tobit` |
| All sections | `config.AnalysisConfig` | `cli.run_analysis` |

## Data

No external data. The regression, panel and Tobit samples are the small tables typed in the
article (`data.py` constants); the IV and Logit data come from seeded generators (seeds 0 and 1)
that draw in the same order as the article's code.

## Layout

```
article.md               the post as published
src/microeconometrics/   config.py, data.py, models.py, cli.py (python -m microeconometrics)
tests/                   data, models, CLI, and parity with the article's code fences
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
