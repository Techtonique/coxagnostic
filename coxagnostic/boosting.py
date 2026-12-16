"""Model-agnostic Cox boosting: any regressor fitted to pseudo-residuals."""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import (
    check_array,
    check_is_fitted,
    has_fit_parameter,
)

from .base import CoxSurvivalMixin, check_survival_target
from .likelihood import CoxPartialLikelihood


class CoxBoostingSurvival(CoxSurvivalMixin, BaseEstimator):
    """Cox proportional hazards model boosted with any regressor.

    The log relative hazard is built additively,
    f = learning_rate * sum_m h_m(x), where each h_m is a clone of `obj`
    fitted to the gradient of the Cox log partial likelihood w.r.t. f
    (functional gradient ascent), or to a Newton target.

    Parameters
    ----------
    obj : regressor, default=None
        Any object with ``fit(X, y)`` and ``predict(X)``. Defaults to
        ``DecisionTreeRegressor(max_depth=3)``. Flexible learners (forests,
        kNN with small k, Gaussian processes) need a small learning rate.

    n_estimators : int, default=100
        Maximum number of boosting rounds.

    learning_rate : float, default=0.1
        Shrinkage applied to each base learner.

    newton_step : bool, default=False
        If True, fit `obj` to gradient / hessian_diagonal with sample weights
        hessian_diagonal (diagonal Newton boosting). Requires `obj.fit` to
        accept ``sample_weight``.

    max_newton_target : float, default=5.0
        Absolute bound on Newton targets, which can be large when the
        Hessian diagonal is tiny.

    row_sample : float, default=1.0
        Fraction of subjects used to fit each base learner (stochastic
        boosting). Gradients always use all subjects.

    validation_fraction : float, default=0.0
        Fraction of subjects held out for early stopping on the validation
        log partial likelihood. 0 disables early stopping.

    n_iter_no_change : int, default=10
        Rounds without validation improvement before stopping.

    seed : int, default=123
        Seed for subsampling and the validation split.

    verbose : int, default=0
        Print the training log partial likelihood every 10 rounds if > 0.

    Attributes
    ----------
    estimators_ : list of fitted regressors

    n_estimators_ : int
        Number of rounds kept (after early stopping).

    train_log_likelihood_ : list of float
        Training log partial likelihood after each round.

    validation_log_likelihood_ : list of float
        Validation log partial likelihood after each round (if used).

    event_times_, cumulative_baseline_hazard_, risk_score_shift_ :
        Breslow baseline hazard (see `CoxSurvivalMixin`).
    """

    def __init__(
        self,
        obj=None,
        n_estimators=100,
        learning_rate=0.1,
        newton_step=False,
        max_newton_target=5.0,
        row_sample=1.0,
        validation_fraction=0.0,
        n_iter_no_change=10,
        seed=123,
        verbose=0,
    ):
        self.obj = obj
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.newton_step = newton_step
        self.max_newton_target = max_newton_target
        self.row_sample = row_sample
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.seed = seed
        self.verbose = verbose

    def fit(self, X, y):
        """Fit the boosted Cox model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        y : structured array (event, time) or array of shape (n_samples, 2)
            with columns (time, event).

        Returns
        -------
        self : object
        """
        X = check_array(X)
        time, event = check_survival_target(y)
        random_generator = np.random.default_rng(self.seed)
        base_regressor = (
            DecisionTreeRegressor(max_depth=3, random_state=self.seed)
            if self.obj is None
            else self.obj
        )
        if self.newton_step and not has_fit_parameter(
            base_regressor, "sample_weight"
        ):
            raise ValueError(
                "newton_step=True requires obj.fit(..., sample_weight=...)"
            )

        # optional hold-out set for early stopping
        n_samples = X.shape[0]
        use_validation = self.validation_fraction > 0
        if use_validation:
            permutation = random_generator.permutation(n_samples)
            n_validation = max(
                2, int(round(self.validation_fraction * n_samples))
            )
            validation_index = permutation[:n_validation]
            train_index = permutation[n_validation:]
            X_validation = X[validation_index]
            likelihood_validation = CoxPartialLikelihood(
                time[validation_index], event[validation_index]
            )
            risk_scores_validation = np.zeros(n_validation)
        else:
            train_index = np.arange(n_samples)
        X_train = X[train_index]
        likelihood_train = CoxPartialLikelihood(
            time[train_index], event[train_index]
        )
        n_train = X_train.shape[0]
        n_rows_per_round = max(2, int(round(self.row_sample * n_train)))

        risk_scores_train = np.zeros(
            n_train
        )  # f starts at 0 (any constant cancels)
        self.estimators_ = []
        self.train_log_likelihood_ = []
        self.validation_log_likelihood_ = []
        best_validation, best_n_estimators, rounds_without_improvement = (
            -np.inf,
            0,
            0,
        )

        for iteration in range(self.n_estimators):
            gradient = likelihood_train.gradient(risk_scores_train)
            if self.newton_step:
                hessian_diagonal = likelihood_train.negative_hessian_diagonal(
                    risk_scores_train
                )
                is_informative = hessian_diagonal > 1e-12
                target = np.where(
                    is_informative,
                    gradient / np.where(is_informative, hessian_diagonal, 1.0),
                    0.0,
                )
                target = np.clip(
                    target, -self.max_newton_target, self.max_newton_target
                )
                sample_weight = hessian_diagonal
            else:
                target, sample_weight = gradient, None

            row_index = (
                random_generator.choice(
                    n_train, n_rows_per_round, replace=False
                )
                if n_rows_per_round < n_train
                else np.arange(n_train)
            )
            regressor = clone(base_regressor)
            if sample_weight is None:
                regressor.fit(X_train[row_index], target[row_index])
            else:
                regressor.fit(
                    X_train[row_index],
                    target[row_index],
                    sample_weight=sample_weight[row_index],
                )
            self.estimators_.append(regressor)
            risk_scores_train += self.learning_rate * regressor.predict(X_train)
            self.train_log_likelihood_.append(
                likelihood_train.log_likelihood(risk_scores_train)
            )
            if self.verbose > 0 and iteration % 10 == 0:
                print(
                    f"round {iteration}: train log-lik {self.train_log_likelihood_[-1]:.4f}"
                )

            if use_validation:
                risk_scores_validation += (
                    self.learning_rate * regressor.predict(X_validation)
                )
                current_validation = likelihood_validation.log_likelihood(
                    risk_scores_validation
                )
                self.validation_log_likelihood_.append(current_validation)
                if current_validation > best_validation:
                    best_validation = current_validation
                    best_n_estimators = iteration + 1
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                    if rounds_without_improvement >= self.n_iter_no_change:
                        break

        if use_validation:
            self.estimators_ = self.estimators_[:best_n_estimators]
        self.n_estimators_ = len(self.estimators_)
        self.n_features_in_ = X.shape[1]
        return self._fit_baseline_hazard(time, event, self.predict(X))

    def predict(self, X):
        """Predicted log relative hazards (higher means higher risk).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        risk_scores : ndarray of shape (n_samples,)
        """
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        risk_scores = np.zeros(X.shape[0])
        for regressor in self.estimators_:
            risk_scores += self.learning_rate * regressor.predict(X)
        return risk_scores
