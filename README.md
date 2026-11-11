# Bayesian MA-HMM for اهرم

This project reads daily price history from Neon PostgreSQL, calculates
log returns and a **trailing** moving average, then fits a three-state Bayesian
Gaussian HMM with Gibbs sampling. The states are ordered by posterior mean
moving-average return and labeled Bearish, Neutral, and Bullish.

The sampler follows the Bayesian hidden-Markov/Gibbs approach in the reference
implementation, using conjugate Normal-Inverse-Gamma emission priors and
Dirichlet priors for initial and transition probabilities. Unlike the
reference data helper's forward-looking moving-average window, this project
uses only returns available on or before each date.

Reference: [Data Driven Investment Strategies Using Bayesian Inference in
Regime-Switching Models](https://github.com/elchd/Data_driven_investment_strategies_using_Bayesian_inference_in_regime_switching_models).

## Neon PostgreSQL

The engine reads from `market.daily_prices` in Neon PostgreSQL using
`psycopg` 3 and required SSL (`sslmode=require`). Configure these environment
variables before running:

| Variable | Required | Default |
|---|---:|---|
| `NEON_HOST` | Yes | — |
| `NEON_DATABASE` | No | `neondb` |
| `NEON_USER` | Yes | — |
| `NEON_PASSWORD` | Yes | — |
| `NEON_PORT` | No | `5432` |
| `NEON_SSLMODE` | No | `require` |

Use `.env.example` as a template for your local environment; the program reads
variables from the process environment and does not load `.env` automatically.
Do not commit `.env` or paste database credentials into source code. The loader selects the
requested symbol and maps `trade_date_jalali` to `date`, `pc` to `close`,
`pcc`, `pcp`, `pl` to `last_price`, `pmin` to `low`, `pmax` to `high`,
`py` to `yesterday`, `tvol` to `volume`, `tval` to `value`, and `tno` to
`trade_count`. This preserves the DataFrame column names expected by the
existing preprocessing and engine. Dates are read in ascending order; Jalali
date values are kept as strings and not converted to another calendar.

## Run

Install dependencies and run from the project root:

```powershell
python -m pip install -r requirements.txt
python main.py --window 5 --train-fraction 0.8 --iterations 500 --burn-in 200 --chains 4
```

On PowerShell, environment variables can be set for the current process with
`$env:NEON_HOST = "..."`, `$env:NEON_USER = "..."`, and
`$env:NEON_PASSWORD = "..."`. Never put actual credentials in the example
file or commit them.

Use `python main.py --help` to see all supported parameters. The daily Jalali
date value is preserved as-is and sorted chronologically as an ISO-like
`YYYY-MM-DD` string; no calendar conversion is performed.

## Outputs

- `outputs/results/daily_regimes.csv`: daily prices, log returns, trailing MA,
  regime labels, and posterior probabilities.
- `outputs/results/transition_matrix.csv`: posterior mean transition matrix.
- `outputs/results/regime_statistics.csv`: posterior MA-return and
  probability-weighted raw-return means/variances, occupancy, and expected
  state duration.
- `outputs/diagnostics/mcmc_diagnostics.csv`: per-parameter split-chain
  R-hat, effective sample size, and convergence flag.
- `outputs/diagnostics/mcmc_traces.csv` and `model_report.json`.
- `outputs/figures/price_regimes.png`, `regime_probabilities.png`, and
  `mcmc_traces.png`.

The chronological training period is reported as `historical_reconstruction`:
its posterior state probabilities condition on the complete training sample
and are for retrospective analysis. Subsequent observations are labeled
`forward_filter` and filtered sequentially from the training endpoint using
only observations up to and including the current date. These filtered
probabilities—not retrospective training labels—are the appropriate series
for avoiding look-ahead when evaluating a strategy. The model describes the
underlying asset's regime, not option-contract prices or valuation.

The report includes the mean pairwise standardized distance between emission
means (SDS), transition-based expected regime duration, chain traces, split
R-hat, and effective sample size. Convergence is flagged when all reported
parameters have R-hat at most 1.1 and effective sample size at least 100.
