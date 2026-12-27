# Bayesian Six-State Return/Volatility HMM

## Purpose

This is an independent six-state alternative to the existing three-state
Gaussian HMM and GARCH(1,1)-t HMM.  It does not replace or modify those
implementations.

## Observation model

At time t the observation is the two-dimensional vector

`X_t = [r_t, RV_t]`,

where `r_t` is the daily log return and `RV_t` is a backward-looking rolling
population standard deviation of the previous 20 daily returns:

`RV_t = sd(r[t-20:t])`.

The implementation calculates the rolling window on historical returns and
shifts it forward once, so observation t never receives t+1 or later
information.  Missing returns remain missing time steps; they do not shift
the state chain or enter emission likelihood calculations.  A row with a
missing return or realized-volatility value contributes no emission update.
Scaling is fitted only with complete training rows and is then applied to
validation/test observations.

The multivariate Gaussian assumes a state-specific elliptical emission
shape, linear return/volatility relationships, and locally constant
covariance conditional on the latent state.  It is not a heavy-tailed
emission model and is sensitive to extreme observations and covariance
misspecification.  GARCH-t preprocessing may be preferable in tails.

## Latent states

Economic labels are applied only as an identification convention:

1. Low-volatility bullish
2. High-volatility bullish
3. Low-volatility neutral
4. High-volatility neutral
5. Low-volatility bearish
6. High-volatility bearish

The model learns means and covariance matrices from observations.  The labels
do not impose artificial observations or state assignments.  Indistinguishable
states must be reported as such rather than interpreted as six confirmed
economic regimes.

## Priors

Initial probabilities receive a Dirichlet prior with concentration one.
Transition rows receive a Dirichlet(1) prior plus persistence concentration
10 on the diagonal.  State means and covariances receive a Normal-Inverse-
Wishart prior with:

* `m0` equal to the training-data mean,
* `kappa0 = 0.01`,
* `nu0 = d + 2`,
* `Lambda0` derived from the training covariance,

with a lower eigenvalue floor for numerical and positive-definiteness
stability.  These priors scale naturally to standardized or training-scaled
observations.  Returned covariance matrices are symmetric positive definite.

## Sampling

Each chain uses four Gibbs components:

1. Forward-filter/backward-sample the complete latent path.
2. Sample initial probabilities from their Dirichlet posterior.
3. Sample transition rows from Dirichlet posteriors.
4. Sample each state mean/covariance pair from the NIW posterior.

Forward filtering uses logsumexp and normalized log-alpha values.  Missing
emissions contribute a flat likelihood.  The implementation uses distinct
MCMC chain seeds derived from one reproducible seed.

## Identification

After every Gibbs update, latent states and all associated parameters are
permuted together.  The permutation splits empirical states into low/high
volatility groups by mean volatility, then orders each group from bullish
to bearish by mean return.  This ordering is more informative than mean-
return-only sorting, but it is not proof of six well-separated regimes.

Initial clustering is random restart-free Lloyd/K-means initialization for
sampler startup only; it is not a hard state constraint, and every posterior
draw is resampled with FFBS.

## Convergence

The trace table contains rank-normalized R-hat, Bulk ESS, and Tail ESS inputs.
The diagnostic threshold is R-hat <= 1.01 and Bulk/Tail ESS >= 100 for every
reported parameter.  A run can execute successfully and estimate posterior
draws without being converged.  Draws must not be interpreted as converged
until all diagnostics support that conclusion.

The initial configuration is 4 chains, 2000 iterations, 1000 warmup, thinning
1, and seed 2026.  It is an experimental configuration, not an asserted
convergence configuration.

## Validation

Use chronological training, validation, and test periods.  Fit the scaler,
realized-volatility window, and all sampler parameters only on the training
period.  Evaluate held-out state probabilities and one-step predictive
performance separately.  Compare occupancy, persistence, transition
uncertainty, window stability, and posterior predictive checks against the
existing three-state model.  Report indistinguishable or low-occupancy states
as a negative scientific result.

## Existing implementation audit

Before this addition, the existing implementation was a one-dimensional
Gaussian HMM for standardized returns.  Its issues relevant to reuse were:

* it hard-coded exactly three states,
* its label switch is by return mean only, not a multivariate canonical rule,
* it used scalar emission variance rather than covariance,
* it used a weak, empirical scalar variance prior,
* transition, FFBS, and missing-emission code was coupled to the 1D module,
* GARCH preprocessing was kept separate and may not express return/volatility
  state interactions directly.

The six-state module therefore uses separate 2D data structures and posterior
draw classes while retaining compatibility with existing three-state APIs.

## Colab

Install dependencies and set the existing Neon environment variables before
calling the module, mirroring `main.py`'s data pipeline:

```python
from src.preprocessing.returns import prepare_returns
from src.preprocessing.realized_volatility import build_observations, ObservationScaler
from src.inference.six_state_hmm import BayesianSixStateGaussianHMM

prepared = prepare_returns(history)
returns = prepared["log_return"].to_numpy()
observations = build_observations(returns, window=20)

train_count = int(len(observations) * 0.8)
scaler = ObservationScaler().fit(observations[:train_count])
train_x = scaler.transform(observations[:train_count])
test_x = scaler.transform(observations[train_count:])

model = BayesianSixStateGaussianHMM(
    iterations=2000, warmup=1000, chains=4, thin=1, seed=2026
).fit(train_x)
result = model.predict(train_x, test_x)
```
