"""Compare Cox models with different risk-score mappings on held-out data."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from coxagnostic import (
    CoxBoostingSurvival,
    CoxGPSurvival,
    CoxRVFLSurvival,
    concordance_index,
    make_survival_target,
)

# non-linear proportional hazards data
random_generator = np.random.default_rng(42)
n_samples = 1000
X = random_generator.standard_normal((n_samples, 6))
true_risk_scores = X[:, 0] - 0.5 * X[:, 1] + np.sin(2 * X[:, 2]) + 0.5 * X[:, 3] * X[:, 4]
event_time = random_generator.exponential(np.exp(-true_risk_scores))
censoring_time = random_generator.exponential(1.5, n_samples)
y = make_survival_target(
    np.minimum(event_time, censoring_time), event_time <= censoring_time
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

models = {
    "linear Cox (ridge)": CoxRVFLSurvival(n_hidden_features=0, lambda_reg=1e-2),
    "RVFL Cox": CoxRVFLSurvival(n_hidden_features=100, lambda_reg=10.0),
    "GP Cox (Laplace)": CoxGPSurvival(),
    "boosting, trees": CoxBoostingSurvival(
        obj=DecisionTreeRegressor(max_depth=3), n_estimators=300, learning_rate=0.05,
        validation_fraction=0.2,
    ),
    "boosting, trees, Newton": CoxBoostingSurvival(
        obj=DecisionTreeRegressor(max_depth=3), n_estimators=300, learning_rate=0.05,
        newton_step=True, validation_fraction=0.2,
    ),
    "boosting, extra trees": CoxBoostingSurvival(
        obj=ExtraTreesRegressor(n_estimators=20, max_depth=4, random_state=0),
        n_estimators=200, learning_rate=0.05, validation_fraction=0.2,
    ),
    "boosting, kernel ridge": CoxBoostingSurvival(
        obj=KernelRidge(alpha=10.0, kernel="rbf", gamma=0.2), n_estimators=200,
        learning_rate=0.1, validation_fraction=0.2,
    ),
}

print(f"{'model':<26} {'test C-index':>12}")
for model_name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{model_name:<26} {model.score(X_test, y_test):>12.3f}")

# upper reference: C-index of the true (unknown in practice) risk scores
true_test_scores = (
    X_test[:, 0] - 0.5 * X_test[:, 1] + np.sin(2 * X_test[:, 2]) + 0.5 * X_test[:, 3] * X_test[:, 4]
)
print(f"{'true risk scores (oracle)':<26} "
      f"{concordance_index(y_test['time'], y_test['event'], true_test_scores):>12.3f}")

# survival curves and GP uncertainty for two test subjects
gp_model = models["GP Cox (Laplace)"]
risk_mean, risk_std = gp_model.predict(X_test[:2], return_std=True)
survival_at_times = gp_model.predict_survival_function(X_test[:2], times=[0.25, 0.5, 1.0])
print("GP log-hazard mean +/- std:", np.round(risk_mean, 2), np.round(risk_std, 2))
print("S(t) at t = 0.25, 0.5, 1.0:\n", np.round(survival_at_times, 3))
