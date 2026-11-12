# GARCH-HMM Regime Engine for اهرم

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

Training probabilities use the complete training sequence and are retrospective
reconstructions. A forward-filtered probability on date `t` incorporates the
return ending on `t`; align it to a decision made before that return by lagging
it one trading observation.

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
  returns, conditional volatility, regime labels/probabilities, and
  out-of-sample one-step forecast density, mean, and variance.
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
