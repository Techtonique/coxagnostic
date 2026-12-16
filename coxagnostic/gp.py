"""Gaussian process Cox model, Laplace approximation."""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from .base import CoxSurvivalMixin, check_survival_target
from .likelihood import CoxPartialLikelihood


class CoxGPSurvival(CoxSurvivalMixin, BaseEstimator):
    """Cox model with a Gaussian process prior on the log relative hazard.

    f ~ GP(0, k). The posterior mode maximises

        Psi(alpha) = ell(K alpha) - 1/2 alpha^T K alpha,   f = K alpha,

    found by Newton steps in f-space with the dense W = -d^2 ell / d f^2:
    f_new = K (I + W K)^{-1} (W f + grad ell). Concavity in f makes this mode
    search well behaved; the Laplace approximation of the posterior is an
    approximation whose accuracy is not guaranteed. Cost O(n^3): intended
    for n up to a few thousand.

    Kernel hyperparameters are not optimised (the partial likelihood is not
    a full likelihood, so Laplace evidence is only heuristic); tune them by
    cross-validation, e.g. GridSearchCV on ``kernel``.

    Parameters
    ----------
    kernel : sklearn.gaussian_process.kernels.Kernel, default=None
        Covariance on standardised inputs. Defaults to
        ``ConstantKernel(1.0) * RBF(1.0)``.

    max_iter : int, default=50
        Maximum number of Newton iterations.

    tol : float, default=1e-8
        Stop when the relative objective improvement falls below tol.

    Attributes
    ----------
    kernel_ : fitted copy of the kernel

    alpha_ : ndarray of shape (n_samples,)
        Mode in alpha-space (equals grad ell at the mode).

    laplace_matrix_ : ndarray of shape (n_samples, n_samples)
        (I + W K)^{-1} W at the mode, used for predictive variances.

    n_iter_ : int

    log_posterior_ : float
        Psi at the mode.

    event_times_, cumulative_baseline_hazard_, risk_score_shift_ :
        Breslow baseline hazard (see `CoxSurvivalMixin`).
    """

    def __init__(self, kernel=None, max_iter=50, tol=1e-8):
        self.kernel = kernel
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        """Find the posterior mode of f by damped Newton steps.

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
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X)
        self.X_train_scaled_ = self.scaler_.transform(X)
        self.kernel_ = (
            ConstantKernel(1.0) * RBF(1.0)
            if self.kernel is None
            else clone(self.kernel)
        )
        kernel_matrix = self.kernel_(self.X_train_scaled_)
        likelihood = CoxPartialLikelihood(time, event)
        n_samples = X.shape[0]
        identity = np.eye(n_samples)

        def log_posterior(alpha, risk_scores):
            return (
                likelihood.log_likelihood(risk_scores)
                - 0.5 * alpha @ risk_scores
            )

        alpha = np.zeros(n_samples)
        risk_scores = np.zeros(n_samples)
        current_objective = log_posterior(alpha, risk_scores)
        for iteration in range(1, self.max_iter + 1):
            gradient = likelihood.gradient(risk_scores)
            negative_hessian = likelihood.negative_hessian(risk_scores)
            # Newton target in alpha-space: (I + W K)^{-1} (W f + grad)
            alpha_newton = np.linalg.solve(
                identity + negative_hessian @ kernel_matrix,
                negative_hessian @ risk_scores + gradient,
            )
            alpha_direction = alpha_newton - alpha

            # backtracking: accept the first step size that improves Psi
            step_size = 1.0
            while True:
                candidate_alpha = alpha + step_size * alpha_direction
                candidate_risk_scores = kernel_matrix @ candidate_alpha
                candidate_objective = log_posterior(
                    candidate_alpha, candidate_risk_scores
                )
                if (
                    candidate_objective >= current_objective
                    or step_size < 1e-10
                ):
                    break
                step_size *= 0.5

            improvement = candidate_objective - current_objective
            alpha, risk_scores = candidate_alpha, candidate_risk_scores
            current_objective = candidate_objective
            if improvement <= self.tol * (1.0 + abs(current_objective)):
                break

        negative_hessian = likelihood.negative_hessian(risk_scores)
        self.alpha_ = alpha
        self.laplace_matrix_ = np.linalg.solve(
            identity + negative_hessian @ kernel_matrix, negative_hessian
        )
        self.n_iter_ = iteration
        self.log_posterior_ = current_objective
        return self._fit_baseline_hazard(time, event, risk_scores)

    def predict(self, X, return_std=False):
        """Posterior mean (and Laplace standard deviation) of the log hazard.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        return_std : bool, default=False
            Also return sqrt(k** - k*^T (I + W K)^{-1} W k*).

        Returns
        -------
        risk_scores : ndarray of shape (n_samples,)

        risk_scores_std : ndarray of shape (n_samples,), if return_std
        """
        check_is_fitted(self, "alpha_")
        X_scaled = self.scaler_.transform(check_array(X))
        cross_kernel = self.kernel_(X_scaled, self.X_train_scaled_)
        risk_scores = cross_kernel @ self.alpha_
        if not return_std:
            return risk_scores
        prior_variance = self.kernel_.diag(X_scaled)
        explained_variance = np.sum(
            (cross_kernel @ self.laplace_matrix_) * cross_kernel, axis=1
        )
        return risk_scores, np.sqrt(
            np.maximum(prior_variance - explained_variance, 0.0)
        )
