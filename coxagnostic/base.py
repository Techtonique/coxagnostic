"""Shared utilities: survival targets, Breslow baseline hazard, C-index, mixin."""

import numpy as np


def make_survival_target(time, event):
    """Build a structured survival target, compatible with scikit-survival.

    Parameters
    ----------
    time : array-like of shape (n_samples,)
        Observed times.

    event : array-like of shape (n_samples,)
        Event indicators (1 or True: event, 0 or False: censored).

    Returns
    -------
    y : structured ndarray of shape (n_samples,)
        Fields ``event`` (bool) and ``time`` (float).
    """
    y = np.empty(len(time), dtype=[("event", bool), ("time", float)])
    y["event"] = np.asarray(event).astype(bool)
    y["time"] = np.asarray(time, dtype=float)
    return y


def check_survival_target(y):
    """Extract (time, event) from a survival target.

    Parameters
    ----------
    y : structured array or array-like of shape (n_samples, 2)
        Either a structured array with a boolean event field and a float
        time field (scikit-survival convention), or a 2-column array whose
        columns are (time, event).

    Returns
    -------
    time : ndarray of shape (n_samples,)

    event : ndarray of shape (n_samples,), values in {0., 1.}
    """
    y = np.asarray(y)
    if y.dtype.names is not None:
        if len(y.dtype.names) != 2:
            raise ValueError("structured y must have exactly two fields")
        boolean_fields = [
            name for name in y.dtype.names if y[name].dtype == bool
        ]
        event_field = boolean_fields[0] if boolean_fields else y.dtype.names[0]
        time_field = [name for name in y.dtype.names if name != event_field][0]
        time, event = y[time_field], y[event_field]
    elif y.ndim == 2 and y.shape[1] == 2:
        time, event = y[:, 0], y[:, 1]
    else:
        raise ValueError(
            "y must be a structured array (event, time) or an array of shape (n, 2) "
            "with columns (time, event)"
        )
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    if not np.all(np.isin(event, (0.0, 1.0))):
        raise ValueError("event indicators must be 0/1 or boolean")
    if event.sum() == 0:
        raise ValueError("at least one event is required")
    return time, event


def estimate_breslow_baseline(time, event, risk_scores):
    """Breslow estimator of the cumulative baseline hazard.

    H_0(t) = sum_{event times u <= t} d(u) / sum_{j: t_j >= u} exp(f_j - shift)

    The returned hazard is on the shifted scale: the cumulative hazard of a
    subject with score f is H_0(t) * exp(f - shift).

    Parameters
    ----------
    time : ndarray of shape (n_samples,)

    event : ndarray of shape (n_samples,)

    risk_scores : ndarray of shape (n_samples,)
        Fitted log relative hazards of the training subjects.

    Returns
    -------
    event_times : ndarray of shape (n_event_times,)
        Distinct event times, increasing.

    cumulative_baseline_hazard : ndarray of shape (n_event_times,)

    shift : float
        Shift applied to the risk scores (their maximum).
    """
    shift = float(np.max(risk_scores))
    sort_index = np.argsort(time, kind="mergesort")
    time_sorted = time[sort_index]
    exp_risk_scores_sorted = np.exp(risk_scores[sort_index] - shift)
    reverse_cumulative_sum = np.cumsum(exp_risk_scores_sorted[::-1])[::-1]

    event_times, n_events_at_time = np.unique(
        time[event == 1], return_counts=True
    )
    first_position_at_time = np.searchsorted(
        time_sorted, event_times, side="left"
    )
    risk_set_totals = reverse_cumulative_sum[first_position_at_time]
    cumulative_baseline_hazard = np.cumsum(n_events_at_time / risk_set_totals)
    return event_times, cumulative_baseline_hazard, shift


def concordance_index(time, event, risk_scores):
    """Harrell's concordance index.

    A pair (i, j) is comparable when t_i < t_j and subject i had the event;
    it is concordant when f_i > f_j. Ties in risk scores count 0.5.

    Parameters
    ----------
    time : array-like of shape (n_samples,)

    event : array-like of shape (n_samples,)

    risk_scores : array-like of shape (n_samples,)
        Higher score means higher risk.

    Returns
    -------
    c_index : float
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    risk_scores = np.asarray(risk_scores, dtype=float)
    n_concordant, n_comparable = 0.0, 0.0
    # one vectorised comparison per event: O(n_events * n_samples)
    for index in np.flatnonzero(event == 1):
        later = time > time[index]
        n_comparable += later.sum()
        n_concordant += np.sum(risk_scores[index] > risk_scores[later])
        n_concordant += 0.5 * np.sum(risk_scores[index] == risk_scores[later])
    return n_concordant / n_comparable if n_comparable > 0 else np.nan


class CoxSurvivalMixin:
    """Survival predictions shared by all Cox estimators.

    Subclasses implement ``predict(X)`` (log relative hazards) and call
    ``_fit_baseline_hazard`` at the end of ``fit``.
    """

    def _fit_baseline_hazard(self, time, event, train_risk_scores):
        """Store the Breslow baseline hazard of the fitted model."""
        (
            self.event_times_,
            self.cumulative_baseline_hazard_,
            self.risk_score_shift_,
        ) = estimate_breslow_baseline(time, event, train_risk_scores)
        return self

    def predict_cumulative_hazard_function(self, X, times=None):
        """Cumulative hazard H(t | x) = H_0(t) exp(f(x)).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        times : array-like of shape (n_times,), default=None
            Evaluation times; defaults to the training event times.

        Returns
        -------
        cumulative_hazard : ndarray of shape (n_samples, n_times)
        """
        times = (
            self.event_times_
            if times is None
            else np.asarray(times, dtype=float)
        )
        # right-continuous step function H_0, equal to 0 before the first event
        position = np.searchsorted(self.event_times_, times, side="right") - 1
        baseline_at_times = np.where(
            position >= 0,
            self.cumulative_baseline_hazard_[np.maximum(position, 0)],
            0.0,
        )
        relative_hazard = np.exp(self.predict(X) - self.risk_score_shift_)
        return relative_hazard[:, None] * baseline_at_times[None, :]

    def predict_survival_function(self, X, times=None):
        """Survival function S(t | x) = exp(-H(t | x)).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        times : array-like of shape (n_times,), default=None
            Evaluation times; defaults to the training event times.

        Returns
        -------
        survival : ndarray of shape (n_samples, n_times)
        """
        return np.exp(-self.predict_cumulative_hazard_function(X, times))

    def score(self, X, y):
        """Harrell's C-index of the predicted risk scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        y : survival target (see `check_survival_target`)

        Returns
        -------
        c_index : float
        """
        time, event = check_survival_target(y)
        return concordance_index(time, event, self.predict(X))
