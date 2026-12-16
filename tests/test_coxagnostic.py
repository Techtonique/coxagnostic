"""Tests: derivatives, agreement with scikit-survival, sklearn compatibility."""

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coxagnostic import (
    CoxAgnosticSurvival,
    CoxBoostingSurvival,
    CoxGPSurvival,
    CoxPartialLikelihood,
    CoxRVFLSurvival,
    concordance_index,
    make_survival_target,
)


def simulate_survival_data(
    n_samples=200, n_features=4, round_times=True, seed=0
):
    """Non-linear proportional hazards data, with ties if round_times."""
    random_generator = np.random.default_rng(seed)
    X = random_generator.standard_normal((n_samples, n_features))
    true_risk_scores = X[:, 0] - 0.5 * X[:, 1] + np.sin(2 * X[:, 2])
    event_time = random_generator.exponential(np.exp(-true_risk_scores))
    censoring_time = random_generator.exponential(1.5, n_samples)
    time = np.minimum(event_time, censoring_time)
    if round_times:
        time = np.round(time, 1) + 0.05  # many ties, strictly positive
    event = (event_time <= censoring_time).astype(float)
    return X, make_survival_target(time, event), true_risk_scores


@pytest.fixture(scope="module")
def data():
    return simulate_survival_data()


def finite_difference_gradient(function, point, step=1e-6):
    """Central differences, used only to test the analytic derivatives."""
    gradient = np.zeros_like(point)
    for index in range(point.size):
        offset = np.zeros_like(point)
        offset[index] = step
        gradient[index] = (
            function(point + offset) - function(point - offset)
        ) / (2 * step)
    return gradient


def test_derivatives_match_finite_differences(data):
    X, y, _ = simulate_survival_data(n_samples=40, seed=1)
    likelihood = CoxPartialLikelihood(y["time"], y["event"])
    risk_scores = np.random.default_rng(2).standard_normal(40)

    numerical_gradient = finite_difference_gradient(
        likelihood.log_likelihood, risk_scores
    )
    np.testing.assert_allclose(
        likelihood.gradient(risk_scores), numerical_gradient, atol=1e-6
    )

    numerical_negative_hessian = -np.column_stack(
        [
            finite_difference_gradient(
                lambda f: likelihood.gradient(f)[k], risk_scores
            )
            for k in range(40)
        ]
    )
    dense = likelihood.negative_hessian(risk_scores)
    np.testing.assert_allclose(dense, numerical_negative_hessian, atol=1e-5)
    np.testing.assert_allclose(
        likelihood.negative_hessian_diagonal(risk_scores),
        np.diag(dense),
        atol=1e-10,
    )
    vectors = np.random.default_rng(3).standard_normal((40, 3))
    np.testing.assert_allclose(
        likelihood.negative_hessian_vector_product(risk_scores, vectors),
        dense @ vectors,
        atol=1e-10,
    )
    assert np.linalg.eigvalsh(dense).min() > -1e-10  # concavity


def test_shift_invariance(data):
    _, y, _ = data
    likelihood = CoxPartialLikelihood(y["time"], y["event"])
    risk_scores = np.random.default_rng(4).standard_normal(len(y))
    assert np.isclose(
        likelihood.log_likelihood(risk_scores),
        likelihood.log_likelihood(risk_scores + 7.0),
    )


def test_linear_case_matches_scikit_survival(data):
    sksurv_linear = pytest.importorskip("sksurv.linear_model")
    X, y, _ = data
    model = CoxRVFLSurvival(
        n_hidden_features=0, direct_link=True, lambda_reg=1e-10, tol=1e-12
    ).fit(X, y)
    X_scaled = model.scaler_.transform(X)
    reference = sksurv_linear.CoxPHSurvivalAnalysis(
        alpha=0.0, ties="breslow"
    ).fit(X_scaled, y)
    np.testing.assert_allclose(
        model.coef_, reference.coef_, rtol=1e-5, atol=1e-6
    )

    # Breslow survival curves agree too
    reference_functions = reference.predict_survival_function(X_scaled[:5])
    reference_survival = np.vstack([fn.y for fn in reference_functions])
    np.testing.assert_allclose(
        model.predict_survival_function(X[:5], times=reference_functions[0].x),
        reference_survival,
        atol=1e-6,
    )


def test_boosting_with_linear_learner_converges_to_linear_cox(data):
    X, y, _ = data
    linear_cox = CoxRVFLSurvival(n_hidden_features=0, lambda_reg=1e-10).fit(
        X, y
    )
    X_scaled = linear_cox.scaler_.transform(X)
    boosted = CoxBoostingSurvival(
        obj=LinearRegression(), n_estimators=500, learning_rate=0.5
    ).fit(X_scaled, y)
    correlation = np.corrcoef(boosted.predict(X_scaled), linear_cox.predict(X))[
        0, 1
    ]
    assert correlation > 0.9999


@pytest.mark.parametrize(
    "model",
    [
        CoxBoostingSurvival(n_estimators=50),
        CoxBoostingSurvival(n_estimators=50, newton_step=True),
        CoxBoostingSurvival(
            obj=KNeighborsRegressor(15),
            n_estimators=30,
            learning_rate=0.05,
            validation_fraction=0.2,
        ),
        CoxRVFLSurvival(n_hidden_features=20, lambda_reg=5.0),
        CoxGPSurvival(),
    ],
)
def test_models_learn_and_predict_valid_survival(model, data):
    X, y, true_risk_scores = data
    model = clone(model).fit(X, y)
    assert concordance_index(y["time"], y["event"], model.predict(X)) > 0.65
    survival = model.predict_survival_function(X[:10])
    assert np.all((survival >= 0) & (survival <= 1))
    assert np.all(np.diff(survival, axis=1) <= 1e-12)  # non-increasing in time


def test_newton_step_requires_sample_weight(data):
    X, y, _ = data
    with pytest.raises(ValueError):
        CoxBoostingSurvival(obj=KNeighborsRegressor(), newton_step=True).fit(
            X, y
        )


def test_gp_predictive_std_and_grid_search(data):
    X, y, _ = data
    mean, std = CoxGPSurvival().fit(X, y).predict(X[:5], return_std=True)
    assert mean.shape == std.shape == (5,) and np.all(std >= 0)
    search = GridSearchCV(
        CoxRVFLSurvival(), {"lambda_reg": [0.1, 10.0]}, cv=3
    ).fit(X, y)
    assert search.best_score_ > 0.6
    CoxBoostingSurvival(obj=Ridge()).fit(
        X, np.column_stack([y["time"], y["event"]])
    )  # (time, event) array


# --------------------------------------------------------------------------- #
# CoxAgnosticSurvival: exact special cases and any regressor
# --------------------------------------------------------------------------- #


def test_agnostic_linear_regression_gives_cox_mle(data):
    sksurv_linear = pytest.importorskip("sksurv.linear_model")
    X, y, _ = data
    model = CoxAgnosticSurvival(obj=LinearRegression(), tol=1e-12).fit(X, y)
    reference = sksurv_linear.CoxPHSurvivalAnalysis(
        alpha=0.0, ties="breslow"
    ).fit(X, y)
    np.testing.assert_allclose(
        model.obj_.coef_, reference.coef_, rtol=1e-5, atol=1e-6
    )
    reference_functions = reference.predict_survival_function(X[:5])
    np.testing.assert_allclose(
        model.predict_survival_function(X[:5], times=reference_functions[0].x),
        np.vstack([function.y for function in reference_functions]),
        atol=1e-6,
    )


def test_agnostic_ridge_gives_ridge_cox(data):
    sksurv_linear = pytest.importorskip("sksurv.linear_model")
    X, y, _ = data
    model = CoxAgnosticSurvival(obj=Ridge(alpha=5.0), tol=1e-12).fit(X, y)
    reference = sksurv_linear.CoxPHSurvivalAnalysis(
        alpha=5.0, ties="breslow"
    ).fit(X, y)
    np.testing.assert_allclose(
        model.obj_.coef_, reference.coef_, rtol=1e-5, atol=1e-6
    )


def test_agnostic_ridge_matches_rvfl_without_hidden_features(data):
    X, y, _ = data
    rvfl = CoxRVFLSurvival(n_hidden_features=0, lambda_reg=5.0, tol=1e-12).fit(
        X, y
    )
    X_scaled = rvfl.scaler_.transform(X)
    model = CoxAgnosticSurvival(obj=Ridge(alpha=5.0), tol=1e-12).fit(
        X_scaled, y
    )
    np.testing.assert_allclose(
        model.obj_.coef_, rvfl.coef_, rtol=1e-5, atol=1e-6
    )


def test_agnostic_kernel_ridge_gives_gaussian_process_posterior_mode(data):
    # mode of ell(f) - alpha/2 * a^T K a, f = K a  <=>  grad ell(f) = alpha * a
    X, y, _ = data
    alpha = 2.0
    model = CoxAgnosticSurvival(
        obj=KernelRidge(alpha=alpha, kernel="rbf", gamma=0.3),
        tol=1e-12,
        max_iter=500,
    ).fit(X, y)
    likelihood = CoxPartialLikelihood(y["time"], y["event"])
    np.testing.assert_allclose(
        likelihood.gradient(model.predict(X)),
        alpha * model.obj_.dual_coef_.ravel(),
        atol=1e-8,
    )


def test_agnostic_pipeline_routes_sample_weight(data):
    X, y, _ = data
    model = CoxAgnosticSurvival(
        obj=make_pipeline(StandardScaler(), LinearRegression()), tol=1e-12
    ).fit(X, y)
    reference = CoxAgnosticSurvival(obj=LinearRegression(), tol=1e-12).fit(X, y)
    assert model.uses_sample_weight_
    assert np.corrcoef(model.predict(X), reference.predict(X))[0, 1] > 1 - 1e-10


def test_agnostic_nnetsauce_rvfl(data):
    nnetsauce = pytest.importorskip("nnetsauce")
    X, y, _ = data
    rvfl = nnetsauce.CustomRegressor(
        obj=Ridge(alpha=5.0), n_hidden_features=20, seed=123
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxAgnosticSurvival(obj=rvfl).fit(X, y)
    assert model.uses_sample_weight_ and model.converged_
    assert model.score(X, y) > 0.65


@pytest.mark.parametrize(
    "regressor",
    [
        RandomForestRegressor(
            n_estimators=50, min_samples_leaf=20, random_state=0
        ),
        HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=0),
        KNeighborsRegressor(30),  # no sample_weight: unweighted update
        KernelRidge(alpha=5.0, kernel="rbf", gamma=0.3),
    ],
)
def test_agnostic_any_regressor(regressor, data):
    X, y, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # tree fixed points may not settle exactly
        model = CoxAgnosticSurvival(obj=regressor, max_iter=30).fit(X, y)
    null_log_likelihood = CoxPartialLikelihood(
        y["time"], y["event"]
    ).log_likelihood(np.zeros(len(y)))
    assert max(model.log_likelihood_) > null_log_likelihood
    assert model.score(X, y) > 0.65
    survival = model.predict_survival_function(X[:10])
    assert np.all((survival >= 0) & (survival <= 1))
    assert np.all(np.diff(survival, axis=1) <= 1e-12)  # non-increasing in time


def test_agnostic_grid_search_on_obj_hyperparameters(data):
    X, y, _ = data
    search = GridSearchCV(
        CoxAgnosticSurvival(obj=Ridge()), {"obj__alpha": [0.1, 10.0]}, cv=3
    ).fit(X, y)
    assert search.best_score_ > 0.6
    CoxAgnosticSurvival().fit(X, np.column_stack([y["time"], y["event"]]))


def test_agnostic_gaussian_process_regressor_gives_gp_cox_mode_and_std(data):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    X, y, _ = data
    kernel = ConstantKernel(1.0) * RBF(1.0)
    reference = CoxGPSurvival(kernel=kernel, tol=1e-12).fit(X, y)
    X_scaled = reference.scaler_.transform(X)  # CoxGPSurvival standardises X
    model = CoxAgnosticSurvival(
        obj=GaussianProcessRegressor(kernel=kernel, optimizer=None),
        sample_weight_as="alpha",
        tol=1e-12,
        max_iter=1000,
    ).fit(X_scaled, y)
    assert model.weighting_ == "noise_variance"
    # same posterior mode (centred: f is defined up to a constant)
    risk_scores = model.predict(X_scaled[:20])
    reference_risk_scores = reference.predict(X[:20])
    np.testing.assert_allclose(
        risk_scores - risk_scores.mean(),
        reference_risk_scores - reference_risk_scores.mean(),
        atol=1e-6,
    )
    # Laplace std with diagonal Hessian: close to, not equal to, the full one
    _, std = model.predict(X_scaled[:20], return_std=True)
    _, reference_std = reference.predict(X[:20], return_std=True)
    assert np.all(std > 0)
    assert np.corrcoef(std, reference_std)[0, 1] > 0.9


def test_agnostic_forwards_kwargs(data):
    from sklearn.linear_model import BayesianRidge

    X, y, _ = data
    model = CoxAgnosticSurvival(obj=BayesianRidge()).fit(X, y)
    mean, std = model.predict(X[:5], return_std=True)
    np.testing.assert_allclose(mean, model.predict(X[:5]))
    assert std.shape == (5,) and np.all(std > 0)
    with pytest.raises(ValueError):
        CoxAgnosticSurvival().fit(X, y, sample_weight=np.ones(len(y)))
    # fit kwargs reach obj.fit at every refit
    pipeline = make_pipeline(StandardScaler(), Ridge())
    CoxAgnosticSurvival(obj=pipeline).fit(
        X, y, standardscaler__sample_weight=None
    )


def test_agnostic_nnetsauce_return_std(data):
    nnetsauce = pytest.importorskip("nnetsauce")
    from sklearn.linear_model import BayesianRidge

    X, y, _ = data
    rvfl = nnetsauce.CustomRegressor(
        obj=BayesianRidge(), n_hidden_features=10, seed=123
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxAgnosticSurvival(obj=rvfl).fit(X, y)
        prediction = model.predict(X[:5], return_std=True)
    assert np.all(prediction.std > 0)
    assert np.all(prediction.lower <= prediction.upper)
