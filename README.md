# coxagnostic

Model-agnostic Cox proportional hazards models, scikit-learn style.

![PyPI](https://img.shields.io/pypi/v/coxagnostic)[![PyPI - License](https://img.shields.io/pypi/l/coxagnostic)](https://github.com/thierrymoudiki/coxagnostic/blob/master/LICENSE)[![Downloads](https://pepy.tech/badge/coxagnostic)](https://pepy.tech/project/coxagnostic) [![Documentation](https://img.shields.io/badge/documentation-is_here-green)](https://techtonique.github.io/coxagnostic/)


Cox proportional hazards with any regressor:

```
h(t | x) = h_0(t) exp(f(x)),   f = obj.predict
```

## Main class: `CoxAgnosticSurvival(obj=...)`

Fits any regressor `obj` through the Cox partial likelihood (Breslow ties)
by iteratively reweighted least squares: each iteration refits a fresh
clone of `obj` on a Newton working response, until f stops changing.

```
w = diag(-d^2 ell / d f^2),  g = d ell / d f
obj.fit(X, f + g / w, sample_weight=w);  f = obj.predict(X)
```

Classical models are special cases, obtained exactly by the choice of
`obj` (checked in the tests):

| `obj` | Cox model obtained |
| --- | --- |
| `LinearRegression()` | Cox MLE (matches scikit-survival) |
| `Ridge(alpha)` | Ridge Cox, penalty alpha/2 ‖beta‖² (matches scikit-survival) |
| `KernelRidge(alpha, kernel)` | Posterior mode of a Gaussian process Cox model, prior covariance K/alpha |
| `nnetsauce.CustomRegressor(obj=Ridge(alpha))` | RVFL Cox |
| Trees, forests, boosting libraries, kNN, ... | Fixed point within obj's function class; complexity set by obj's hyperparameters |

`obj` may be a `Pipeline` (weights go to its last step). Regressors
without `sample_weight` use the unweighted update f + g.

## Other estimators

| Estimator | Risk score f | How the partial likelihood is maximised |
| --- | --- | --- |
| `CoxBoostingSurvival` | Sum of any regressors (`obj`) | Functional gradient (or diagonal Newton) boosting |
| `CoxRVFLSurvival` | Z(x) @ beta, Z = [x, g(x W + b)], W, b random | Damped Newton on ell(Z beta) - lambda/2 ‖beta‖² (strictly concave) |
| `CoxGPSurvival` | Gaussian process | Laplace: Newton in f-space, mode + predictive std |

`CoxPartialLikelihood` gives the log-likelihood, gradient, Hessian diagonal
and Hessian-vector products in O(n) after one sort, and the dense Hessian
when needed. All estimators provide `predict` (log relative hazard),
`predict_survival_function`, `predict_cumulative_hazard_function` (Breslow
baseline) and `score` (Harrell's C-index), and work with `GridSearchCV`.

## Install

### After cloning

```bash
pip install uv
uv venv venv 
source venv/bin/activate
uv pip install -e .
```

### From GitHub

```bash
pip install git+https://github.com/Techtonique/coxagnostic.git
``` 

### From PyPI 

```bash
pip install coxagnostic
```

## Usage

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from coxagnostic import CoxAgnosticSurvival, make_survival_target

y = make_survival_target(time, event)          # or np.column_stack([time, event])

model = CoxAgnosticSurvival(obj=HistGradientBoostingRegressor(max_depth=3)).fit(X, y)
model.predict(X_test)                          # log relative hazards
model.predict_survival_function(X_test, times=[1.0, 2.0])
model.score(X_test, y_test)                    # C-index
```

See `examples/agnostic_demo.py` and `examples/demo.py`. Tests (`pytest tests`)
check derivatives against finite differences, the linear and ridge cases
against scikit-survival's `CoxPHSurvivalAnalysis` (coefficients and survival
curves, with ties), and the Gaussian process posterior mode.

## Notes

- Proportional hazards is kept: only the map from x to log-risk is flexible.
- `CoxAgnosticSurvival` iterations are not monotone in ell: a penalised `obj`
  increases its own penalised objective. Convergence is fast for regularised
  `obj`, slower for flexible ones (the diagonal weights ignore risk-set
  coupling); piecewise constant learners (trees) may not settle exactly and
  stop at `max_iter` with a `ConvergenceWarning`. Use `step_size < 1` if
  iterations oscillate.
- f is identified up to a constant; the baseline hazard absorbs it.
- `lambda_reg` scales with the number of events; tune it by cross-validation.
- GP kernel hyperparameters are not optimised: tune them by cross-validation.
- Flexible boosting learners (forests, kNN, kernels) need a small learning
  rate and early stopping.
