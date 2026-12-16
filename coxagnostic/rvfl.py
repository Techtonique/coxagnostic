"""Cox model on random vector functional link (RVFL) features, fitted by Newton."""

import warnings

import numpy as np
from scipy.stats import qmc
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from .base import CoxSurvivalMixin, check_survival_target
from .likelihood import CoxPartialLikelihood

ACTIVATIONS = {
    "relu": lambda x: np.maximum(x, 0.0),
    "tanh": np.tanh,
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "linear": lambda x: x,
}


class CoxRVFLSurvival(CoxSurvivalMixin, BaseEstimator):
    """Ridge-penalised Cox model on RVFL features.

    f(x) = Z(x) @ beta, with Z(x) = [x_scaled, g(x_scaled @ W + b)] where W, b
    are random and fixed. beta maximises

        ell(Z beta) - lambda_reg / 2 * ||beta||^2

    by damped Newton-Raphson. The problem is strictly concave for
    lambda_reg > 0, so the maximiser is unique. With n_hidden_features=0 and
    direct_link=True, this is the ridge Cox model on standardised features.

    Parameters
    ----------
    n_hidden_features : int, default=50
        Number of random hidden features.

    activation_name : {"relu", "tanh", "sigmoid", "linear"}, default="relu"
        Activation g of the hidden layer.

    nodes_sim : {"sobol", "uniform", "gaussian"}, default="sobol"
        How hidden-layer weights are drawn; "sobol" and "uniform" lie in [-1, 1].

    bias : bool, default=True
        Whether the hidden layer has a random bias b.

    direct_link : bool, default=True
        Whether the standardised inputs are kept next to the hidden features.

    lambda_reg : float, default=1.0
        Ridge penalty. Scales with the log-likelihood, which grows with the
        number of events: tune it, e.g. with GridSearchCV.

    max_iter : int, default=100
        Maximum number of Newton iterations.

    tol : float, default=1e-8
        Stop when the relative objective improvement falls below tol.

    seed : int, default=123
        Seed of the hidden-layer weights.

    Attributes
    ----------
    coef_ : ndarray of shape (n_design_features,)
        Fitted beta.

    hidden_weights_ : ndarray of shape (n_features, n_hidden_features)

    hidden_bias_ : ndarray of shape (n_hidden_features,)

    n_iter_ : int
        Newton iterations performed.

    penalized_log_likelihood_ : float
        Objective at the solution.

    event_times_, cumulative_baseline_hazard_, risk_score_shift_ :
        Breslow baseline hazard (see `CoxSurvivalMixin`).
    """

    def __init__(
        self,
        n_hidden_features=50,
        activation_name="relu",
        nodes_sim="sobol",
        bias=True,
        direct_link=True,
        lambda_reg=1.0,
        max_iter=100,
        tol=1e-8,
        seed=123,
    ):
        self.n_hidden_features = n_hidden_features
        self.activation_name = activation_name
        self.nodes_sim = nodes_sim
        self.bias = bias
        self.direct_link = direct_link
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def _simulate_hidden_layer(self, n_features):
        """Draw the random hidden-layer weights and bias."""
        n_columns = n_features + int(self.bias)
        if self.nodes_sim == "sobol":
            with warnings.catch_warnings():  # Sobol prefers powers of 2
                warnings.simplefilter("ignore")
                nodes = qmc.Sobol(
                    d=n_columns, scramble=True, seed=self.seed
                ).random(self.n_hidden_features)
            nodes = 2.0 * nodes - 1.0
        elif self.nodes_sim == "uniform":
            nodes = np.random.default_rng(self.seed).uniform(
                -1.0, 1.0, (self.n_hidden_features, n_columns)
            )
        elif self.nodes_sim == "gaussian":
            nodes = np.random.default_rng(self.seed).standard_normal(
                (self.n_hidden_features, n_columns)
            )
        else:
            raise ValueError(
                "nodes_sim must be 'sobol', 'uniform' or 'gaussian'"
            )
        self.hidden_weights_ = nodes[:, :n_features].T
        self.hidden_bias_ = (
            nodes[:, n_features]
            if self.bias
            else np.zeros(self.n_hidden_features)
        )

    def _create_design_matrix(self, X):
        """Z = [X_scaled, g(X_scaled @ W + b)] (or the hidden part alone)."""
        X_scaled = self.scaler_.transform(X)
        blocks = [X_scaled] if self.direct_link else []
        if self.n_hidden_features > 0:
            activation = ACTIVATIONS[self.activation_name]
            blocks.append(
                activation(X_scaled @ self.hidden_weights_ + self.hidden_bias_)
            )
        if not blocks:
            raise ValueError("need n_hidden_features > 0 or direct_link=True")
        return np.hstack(blocks)

    def fit(self, X, y):
        """Fit beta by damped Newton-Raphson.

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
        if self.activation_name not in ACTIVATIONS:
            raise ValueError(
                f"activation_name must be one of {list(ACTIVATIONS)}"
            )
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X)
        if self.n_hidden_features > 0:
            self._simulate_hidden_layer(X.shape[1])
        design_matrix = self._create_design_matrix(X)
        likelihood = CoxPartialLikelihood(time, event)
        n_design_features = design_matrix.shape[1]
        identity = np.eye(n_design_features)

        def penalized_log_likelihood(coefficients):
            return likelihood.log_likelihood(
                design_matrix @ coefficients
            ) - 0.5 * self.lambda_reg * (coefficients @ coefficients)

        coefficients = np.zeros(n_design_features)
        current_objective = penalized_log_likelihood(coefficients)
        for iteration in range(1, self.max_iter + 1):
            risk_scores = design_matrix @ coefficients
            # gradient and negative Hessian in beta, via the chain rule
            gradient_coefficients = (
                design_matrix.T @ likelihood.gradient(risk_scores)
                - self.lambda_reg * coefficients
            )
            negative_hessian_coefficients = (
                design_matrix.T
                @ likelihood.negative_hessian_vector_product(
                    risk_scores, design_matrix
                )
                + self.lambda_reg * identity
            )
            try:
                newton_direction = np.linalg.solve(
                    negative_hessian_coefficients, gradient_coefficients
                )
            except np.linalg.LinAlgError:  # only possible with lambda_reg = 0
                newton_direction = np.linalg.lstsq(
                    negative_hessian_coefficients,
                    gradient_coefficients,
                    rcond=None,
                )[0]

            # Armijo backtracking line search on the (concave) objective
            step_size, directional_derivative = (
                1.0,
                gradient_coefficients @ newton_direction,
            )
            while True:
                candidate = coefficients + step_size * newton_direction
                candidate_objective = penalized_log_likelihood(candidate)
                if (
                    candidate_objective
                    >= current_objective
                    + 1e-4 * step_size * directional_derivative
                    or step_size < 1e-10
                ):
                    break
                step_size *= 0.5

            improvement = candidate_objective - current_objective
            coefficients, current_objective = candidate, candidate_objective
            if improvement <= self.tol * (1.0 + abs(current_objective)):
                break

        self.coef_ = coefficients
        self.n_iter_ = iteration
        self.penalized_log_likelihood_ = current_objective
        return self._fit_baseline_hazard(
            time, event, design_matrix @ coefficients
        )

    def predict(self, X):
        """Predicted log relative hazards (higher means higher risk).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        risk_scores : ndarray of shape (n_samples,)
        """
        check_is_fitted(self, "coef_")
        return self._create_design_matrix(check_array(X)) @ self.coef_
