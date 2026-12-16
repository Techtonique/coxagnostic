"""CoxAgnosticSurvival: one Cox model class, any regressor as risk score."""

import warnings

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from coxagnostic import (
    CoxAgnosticSurvival,
    concordance_index,
    make_survival_target,
)

warnings.filterwarnings("ignore")


def true_risk_score(X):
    """Log relative hazard used to simulate the data."""
    return (
        X[:, 0] - 0.5 * X[:, 1] + np.sin(2 * X[:, 2]) + 0.5 * X[:, 3] * X[:, 4]
    )


# non-linear proportional hazards data
random_generator = np.random.default_rng(42)
n_samples = 600
X = random_generator.standard_normal((n_samples, 6))
event_time = random_generator.exponential(np.exp(-true_risk_score(X)))
censoring_time = random_generator.exponential(1.5, n_samples)
y = make_survival_target(
    np.minimum(event_time, censoring_time), event_time <= censoring_time
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# f(x) = obj.predict(x), fitted through the Cox partial likelihood
regressors = {
    "Ridge (= ridge Cox)": Ridge(alpha=1.0),
    "KernelRidge (= GP Cox mode)": KernelRidge(
        alpha=5.0, kernel="rbf", gamma=0.2
    ),
    "RandomForest": RandomForestRegressor(
        n_estimators=50, min_samples_leaf=20, random_state=0
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=100, max_depth=3, random_state=0
    ),
    "kNN (unweighted update)": KNeighborsRegressor(30),
}
try:  # RVFL Cox, if nnetsauce is installed
    import nnetsauce as ns

    regressors["nnetsauce RVFL + Ridge"] = ns.CustomRegressor(
        obj=Ridge(alpha=10.0), n_hidden_features=100, seed=123
    )
except ImportError:
    pass

print(
    f"{'CoxAgnosticSurvival(obj=...)':<32} {'refits':>6} {'test C-index':>13}"
)
for regressor_name, regressor in regressors.items():
    model = CoxAgnosticSurvival(obj=regressor, max_iter=30).fit(
        X_train, y_train
    )
    print(
        f"{regressor_name:<32} {model.n_iter_:>6} "
        f"{model.score(X_test, y_test):>13.3f}"
    )
oracle = concordance_index(
    y_test["time"], y_test["event"], true_risk_score(X_test)
)
print(f"{'true risk scores (oracle)':<32} {'':>6} {oracle:>13.3f}")

# survival curves of two test subjects
model = CoxAgnosticSurvival(obj=regressors["RandomForest"], max_iter=30)
model.fit(X_train, y_train)
print("S(t) at t = 0.25, 0.5, 1.0:")
print(
    np.round(
        model.predict_survival_function(X_test[:2], times=[0.25, 0.5, 1.0]), 3
    )
)
