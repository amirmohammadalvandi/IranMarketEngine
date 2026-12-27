# GARCH-HMM Regime Engine for اهرم

The repository also contains an independent experimental six-state
return/realized-volatility HMM at
`src/inference/six_state_hmm.py`.  It does not replace the established
three-state GARCH-t-HMM workflow.  Its observation, prior, FFBS, relabeling,
diagnostic, and Colab usage are documented in
[`docs/six_state_hmm.md`](docs/six_state_hmm.md).

The engine uses one selected architecture: a **GARCH(1,1) model with Student-t
innovations**, followed by a **three-state Bayesian Gaussian HMM** on
volatility-standardized daily log returns. The latent states are ordered by
their fitted standardized-return means and labeled Bearish, Neutral, and
Bullish. This describes the underlying asset's regimes; it does not forecast
option-contract prices or value options.

## Model and data flow

1. Read the selected symbol's daily close prices from Neon PostgreSQL.
2. Validate and chronologically sort Jalali trading dates; calculate
   `r[t] = ln(close[t] / close[t-1])`. No moving-average feature is used.
3. Split returns chronologically into training and out-of-sample periods.
4. Fit GARCH(1,1)-t parameters using **training returns only**. Conditional
   variances use the training-fitted parameters; future variance recursion
   advances one observation at a time.
5. Standardize returns using the corresponding conditional volatility and fit a
   three-state Gaussian HMM to training standardized returns using Gibbs
   sampling with forward-filter backward-sampling state updates.
6. For each future date, produce the one-step predictive density and regime
   filter before the observed return is used to update GARCH volatility and HMM
   state probabilities.

Zero returns are retained as observed market data. Missing returns are kept as
missing HMM emissions without deleting their time steps; the GARCH variance
recursion propagates through missing observations using the conditional
variance expectation. Non-finite or non-positive fitted variances are explicit
errors.

The legacy `prob_bearish`, `prob_neutral`, and `prob_bullish` columns are
retrospective state summaries during training and forward-filtered probabilities
in the test period. For an unambiguous end-of-day interpretation,
`filtered_prob_*` gives the filtered probability of each regime after observing
the current day's return. The HMM filtering distribution is advanced
sequentially; a missing return contributes no emission update. Training rows
are historical reconstructions using posterior parameters fit on the complete
training period, so only the test-period outputs represent forecasts made with
parameters estimated strictly before each reported date.

The `next_day_prob_*` columns are forecasts for the **next trading day**, made
using only information available at the end of the current day and before the
next day's return is observed. For each posterior draw, the forecast is the
current filtered probability vector multiplied by that draw's transition
matrix, `pi[t|t] @ A`; the output is averaged across posterior draws. Thus the
first test-period forecast starts with the final filtered training state and
the posterior transition matrix, draw by draw. For test-period dates, neither
this forecast nor its persistence probability uses the next day's observed
return. `next_day_predicted_regime` is
the regime with the largest aggregated next-day probability, in Bearish,
Neutral, Bullish state order. `regime_persistence_probability` is the
draw-averaged probability that today's regime remains unchanged tomorrow:
`sum_i pi[t|t, i] * A[i, i]`. This weights every regime by its filtered
probability rather than selecting only the most likely current regime.

## Neon PostgreSQL configuration

The loader reads `market.daily_prices` over TLS. Copy `.env.example` only as a
local template and set these variables in the process environment; `.env` is
not loaded automatically and must never be committed.

| Variable | Required | Default |
|---|---:|---|
| `NEON_HOST` | Yes | — |
| `NEON_DATABASE` | No | `neondb` |
| `NEON_USER` | Yes | — |
| `NEON_PASSWORD` | Yes | — |
| `NEON_PORT` | No | `5432` |
| `NEON_SSLMODE` | No | `require` |

The loader parameterizes the requested symbol and selects the matching
`trade_date_jalali` and `pc` fields as date and close. Credentials must only be
provided through environment variables or an approved secret manager.

## Installation and execution

Python 3.11 or newer is recommended.

```powershell
python -m pip install -r requirements.txt
$env:NEON_HOST = "your-neon-host"
$env:NEON_USER = "your-database-user"
$env:NEON_PASSWORD = "your-database-password"
python main.py --symbol اهرم --train-fraction 0.8 --iterations 500 --burn-in 200 --chains 4 --thin 1 --seed 2026
```

`--help` lists the available model, split, and output-directory options. The
seed and MCMC configuration are recorded with every run. Neon credentials are
not needed for the unit tests:

```powershell
python -m pytest -q
```

## Outputs

- `outputs/results/daily_regimes.csv`: daily returns, GARCH-standardized
  returns, conditional volatility, regime labels/probabilities, next-trading-
  day regime forecasts and persistence, and out-of-sample one-step forecast
  density, mean, and variance. `filtered_prob_bearish`,
  `filtered_prob_neutral`, and `filtered_prob_bullish` describe today's state
  after today's return; `next_day_prob_bearish`, `next_day_prob_neutral`, and
  `next_day_prob_bullish` forecast tomorrow before its return is observed.
  `next_day_predicted_regime` is their maximum-probability class, and
  `regime_persistence_probability` is the uncertainty-weighted probability of
  staying in today's regime.
- `outputs/results/transition_matrix.csv`: posterior mean state-transition
  probabilities.
- `outputs/results/regime_statistics.csv`: standardized-emission statistics,
  probability-weighted raw-return statistics, occupancy, and expected
  durations.
- `outputs/diagnostics/model_report.json`: GARCH optimizer and residual
  diagnostics, out-of-sample log predictive density/RMSE/MAE, standardized
  innovation ARCH test, HMM convergence outcome, and transition matrix.
- `outputs/diagnostics/mcmc_diagnostics.csv` and `mcmc_traces.csv`: per-
  parameter rank-normalized R-hat, Bulk ESS, Tail ESS, and sampled traces.
- `outputs/figures/price_regimes.png`, `regime_probabilities.png`, and
  `mcmc_traces.png`.

HMM convergence is reported only when **every** sampled parameter has
rank-normalized R-hat ≤ 1.01, Bulk ESS ≥ 100, and Tail ESS ≥ 100. GARCH
convergence requires a zero optimizer convergence flag and a successful
optimizer result. Failed GARCH convergence stops the run; failed HMM
convergence is reported as false and must not be interpreted as a reliable
posterior fit.

## Development notes

- The HMM's three ordered state means are estimated on standardized returns,
  not raw returns. The GARCH conditional mean and scale map forecasts back to
  raw-return units.
- The raw-return predictive log density includes the change-of-variable
  Jacobian from standardization.
- The configured train fraction is chronological; no future observations are
  used to estimate GARCH or HMM parameters.
- GARCH standardized residuals are checked for normality, serial correlation,
  and remaining ARCH effects. Out-of-sample standardized forecast errors also
  receive an ARCH-LM diagnostic when enough observations are available.
- The local archived SQL snapshot is not the live Neon database and is not used
  by the default execution path.
