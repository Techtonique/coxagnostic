"""Model-agnostic Cox model: one regressor, refitted until it maximises the partial likelihood."""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import (
    check_array,
    check_is_fitted,
    has_fit_parameter,
)

from .base import CoxSurvivalMixin, check_survival_target
from .likelihood import CoxPartialLikelihood


def _accepts_sample_weight(regressor):
    """Whether regressor.fit accepts sample weights (last step for a Pipeline)."""
    if isinstance(regressor, Pipeline):
        return has_fit_parameter(regressor.steps[-1][1], "sample_weight")
    return has_fit_parameter(regressor, "sample_weight")


def _fit_regressor(regressor, X, target, sample_weight=None, **kwargs):
    """Fit, routing sample weights to the last step of a Pipeline."""
    if sample_weight is None:
        return regressor.fit(X, target, **kwargs)
    if isinstance(regressor, Pipeline):
        last_step_name = regressor.steps[-1][0]
        kwargs[f"{last_step_name}__sample_weight"] = sample_weight
        return regressor.fit(X, target, **kwargs)
    return regressor.fit(X, target, sample_weight=sample_weight, **kwargs)


class CoxAgnosticSurvival(CoxSurvivalMixin, BaseEstimator):
    """Cox proportional hazards model whose log relative hazard is obj.predict(X).

    h(t | x) = h_0(t) exp(f(x)),  f = obj.predict.

    The partial likelihood is maximised over the function class of `obj` by
    iteratively reweighted least squares (local scoring). With gradient
    g = d ell / d f and weights w = diag(-d^2 ell / d f^2), each iteration
    refits a fresh clone of `obj` until f stops changing:

        obj.fit(X, f + eta * g / w, sample_weight=w / eta)
        f = obj.predict(X)

    eta = step_size; eta = 1 is a diagonal Newton step. Scaling the weights
    by 1 / eta leaves the fixed point unchanged. For penalised linear
    smoothers the fixed point satisfies X^T g = penalty gradient, so

    - LinearRegression gives the Cox MLE,
    - Ridge(alpha) gives ridge Cox (penalty alpha / 2 ||beta||^2),
    - random features + Ridge gives RVFL Cox,
    - KernelRidge(alpha, kernel) gives the posterior mode of a Gaussian
      process Cox model with prior covariance K / alpha,
    - GaussianProcessRegressor(kernel, optimizer=None) with
      sample_weight_as="alpha" gives the same posterior mode with prior
      covariance K, and predict(X, return_std=True) returns a Laplace
      standard deviation (diagonal Hessian approximation).

    How the weights w reach obj, in order of priority:

    1. ``sample_weight_as`` is set: w is passed as per-sample noise
       variances 1 / w through ``obj.set_params(**{sample_weight_as: 1 / w})``
       (e.g. "alpha" for GaussianProcessRegressor);
    2. ``obj.fit`` accepts ``sample_weight``: weighted refit (IRLS);
    3. otherwise: unweighted target f + eta * g (then, for penalised
       smoothers, the effective penalty is divided by step_size).

    For other regressors (trees, forests, boosting libraries) it is a
    fixed-point scheme, and obj's own hyperparameters regularise f.
    Convergence is not monotone in ell: a penalised smoother increases its
    own penalised objective, which the wrapper does not know. It is fast
    for strongly regularised obj and slower for flexible ones, because
    the diagonal weights ignore risk-set coupling.

    Parameters
    ----------
    obj : regressor or Pipeline, default=None
        Any object with ``fit(X, y[, sample_weight])`` and ``predict(X)``.
        For a Pipeline, weights go to its last step. Defaults to
        ``Ridge(alpha=1.0)``.

    max_iter : int, default=200
        Maximum number of refits.

    tol : float, default=1e-8
        Stop when the largest change in (centred) risk scores falls below
        tol * (1 + max |f|).

    step_size : float, default=1.0
        Damping eta in (0, 1]; decrease it if the iterations oscillate.

    sample_weight_as : str or None, default=None
        Name of an obj parameter that takes per-sample noise variances, used
        to pass the weights as 1 / w (e.g. "alpha" for
        GaussianProcessRegressor, "gaussianprocessregressor__alpha" inside a
        Pipeline). Takes priority over ``sample_weight``.

    Attributes
    ----------
    obj_ : fitted regressor from the last refit

    log_likelihood_ : list of float
        Training log partial likelihood after each refit.

    n_iter_ : int
        Number of refits performed.

    converged_ : bool

    weighting_ : {"noise_variance", "sample_weight", "none"}
        How the weights w were passed to obj.

    uses_sample_weight_ : bool
        Whether the weights w were passed to obj at all.

    event_times_, cumulative_baseline_hazard_, risk_score_shift_ :
        Breslow baseline hazard (see `CoxSurvivalMixin`).
    """

    def __init__(
        self,
        obj=None,
        max_iter=200,
        tol=1e-8,
        step_size=1.0,
        sample_weight_as=None,
    ):
        self.obj = obj
        self.max_iter = max_iter
        self.tol = tol
        self.step_size = step_size
        self.sample_weight_as = sample_weight_as

    def fit(self, X, y, **kwargs):
        """Iterate refits of obj until the risk scores stop changing.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        y : structured array (event, time) or array of shape (n_samples, 2)
            with columns (time, event).

        **kwargs : additional parameters passed to ``obj.fit`` at every
            refit (``sample_weight`` excepted: the weights are set by the
            Cox likelihood).

        Returns
        -------
        self : object
        """
        if "sample_weight" in kwargs:
            raise ValueError(
                "sample_weight is set by the Cox likelihood and cannot be passed"
            )
        X = check_array(X)
        time, event = check_survival_target(y)
        regressor_template = Ridge(alpha=1.0) if self.obj is None else self.obj
        if self.sample_weight_as is not None:
            self.weighting_ = "noise_variance"
        elif _accepts_sample_weight(regressor_template):
            self.weighting_ = "sample_weight"
        else:
            self.weighting_ = "none"
        self.uses_sample_weight_ = self.weighting_ != "none"
        likelihood = CoxPartialLikelihood(time, event)

        risk_scores = np.zeros(X.shape[0])  # start from the null model
        self.log_likelihood_, self.converged_ = [], False
        for iteration in range(1, self.max_iter + 1):
            gradient = likelihood.gradient(risk_scores)
            regressor = clone(regressor_template)
            if self.uses_sample_weight_:
                weights = likelihood.negative_hessian_diagonal(risk_scores)
                is_informative = weights > 1e-12
                # diagonal Newton offset g / w (0 where w = 0, where g = 0 too)
                working_offset = np.where(
                    is_informative,
                    gradient / np.where(is_informative, weights, 1.0),
                    0.0,
                )
                # target f + eta * g / w with weights w / eta: same fixed point for any eta
                sample_weight = weights / self.step_size
                if self.weighting_ == "noise_variance":
                    # w as noise variances 1 / w; uninformative points get huge noise
                    regressor.set_params(
                        **{
                            self.sample_weight_as: 1.0
                            / np.maximum(sample_weight, 1e-12)
                        }
                    )
                    sample_weight = None
            else:
                working_offset, sample_weight = gradient, None

            _fit_regressor(
                regressor,
                X,
                risk_scores + self.step_size * working_offset,
                sample_weight,
                **kwargs,
            )
            new_risk_scores = np.asarray(
                regressor.predict(X), dtype=float
            ).ravel()
            # f is identified up to a constant: compare centred scores
            change = np.max(
                np.abs(
                    (new_risk_scores - new_risk_scores.mean())
                    - (risk_scores - risk_scores.mean())
                )
            )
            risk_scores = new_risk_scores
            self.log_likelihood_.append(likelihood.log_likelihood(risk_scores))
            if not np.isfinite(self.log_likelihood_[-1]):
                raise FloatingPointError(
                    "risk scores diverged: decrease step_size"
                )
            if change <= self.tol * (1.0 + np.max(np.abs(risk_scores))):
                self.converged_ = True
                break

        if not self.converged_:
            warnings.warn(
                f"no convergence after {self.max_iter} refits; increase max_iter, "
                "regularise obj, or decrease step_size",
                ConvergenceWarning,
            )
        self.obj_ = regressor
        self.n_iter_ = iteration
        self.n_features_in_ = X.shape[1]
        return self._fit_baseline_hazard(time, event, risk_scores)

    def predict(self, X, **kwargs):
        """Predicted log relative hazards obj_.predict(X).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        **kwargs : additional parameters passed to ``obj_.predict``, e.g.
            ``return_std=True`` for BayesianRidge, ARDRegression,
            GaussianProcessRegressor or nnetsauce's CustomRegressor.

        Returns
        -------
        risk_scores : ndarray of shape (n_samples,)
            Without kwargs.

        prediction : whatever ``obj_.predict(X, **kwargs)`` returns
            With kwargs, e.g. a tuple (mean, std); all on the log relative
            hazard scale. The std is obj's own uncertainty for its last
            weighted fit: a Laplace standard deviation (diagonal Hessian)
            when the weights are exact precisions, as with
            GaussianProcessRegressor and sample_weight_as="alpha".
        """
        check_is_fitted(self, "obj_")
        X = check_array(X)
        if kwargs:
            return self.obj_.predict(X, **kwargs)
        return np.asarray(self.obj_.predict(X), dtype=float).ravel()
