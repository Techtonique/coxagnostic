# coxagnostic

Model-agnostic Cox proportional hazards models, scikit-learn style.

![PyPI](https://img.shields.io/pypi/v/coxagnostic) 

[![PyPI - License](https://img.shields.io/pypi/l/coxagnostic)](https://github.com/thierrymoudiki/coxagnostic/blob/master/LICENSE) 

[![Downloads](https://pepy.tech/badge/coxagnostic)](https://pepy.tech/project/coxagnostic) 

[![Documentation](https://img.shields.io/badge/documentation-is_here-green)](https://techtonique.github.io/coxagnostic/)


The linear predictor of the Cox model is replaced by any risk-score mapping
f(x), fitted through the Cox partial likelihood (Breslow ties):

```
h(t | x) = h_0(t) exp(f(x))
```

| Estimator | Risk score f | How the partial likelihood is maximised |
| --- | --- | --- |
| `CoxRVFLSurvival` | Z(x) @ beta, Z = [x, g(x W + b)], W, b random | Damped Newton on ell(Z beta) - lambda/2 ‖beta‖² (strictly concave) |
| `CoxGPSurvival` | Gaussian process | Laplace: Newton in f-space, mode + predictive std |
| `CoxBoostingSurvival` | Sum of any regressors (`obj`) | Functional gradient (or diagonal Newton) boosting |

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

## Usage

```python
from sklearn.neighbors import KNeighborsRegressor
from coxagnostic import CoxBoostingSurvival, CoxRVFLSurvival, make_survival_target

y = make_survival_target(time, event)          # or np.column_stack([time, event])

model = CoxBoostingSurvival(obj=KNeighborsRegressor(15), learning_rate=0.05,
                            n_estimators=300, validation_fraction=0.2).fit(X, y)
model.predict(X_test)                          # log relative hazards
model.predict_survival_function(X_test, times=[1.0, 2.0])
model.score(X_test, y_test)                    # C-index

CoxRVFLSurvival(n_hidden_features=100, lambda_reg=10.0).fit(X, y)
```

See `examples/demo.py`. Tests (`pytest tests`) check derivatives against
finite differences and the linear case against scikit-survival's
`CoxPHSurvivalAnalysis` (coefficients and survival curves, with ties).

## Notes

- Proportional hazards is kept: only the map from x to log-risk is flexible.
- f is identified up to a constant; the baseline hazard absorbs it.
- `lambda_reg` scales with the number of events; tune it by cross-validation.
- GP kernel hyperparameters are not optimised: tune them by cross-validation.
- Flexible boosting learners (forests, kNN, kernels) need a small learning
  rate and early stopping.
