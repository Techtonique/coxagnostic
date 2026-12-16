"""Cox log partial likelihood (Breslow ties) and its derivatives w.r.t. risk scores.

Every quantity is computed in O(n) after a single O(n log n) sort, using
reverse cumulative sums (risk sets) and forward cumulative sums (events
that occurred at or before a given time). No n x n matrix is formed,
except in `negative_hessian`, which is only needed by the Gaussian process.
"""

import numpy as np


class CoxPartialLikelihood:
    """Cox log partial likelihood, viewed as a function of the risk scores f.

    The log partial likelihood (Breslow handling of ties) is

        ell(f) = sum_i delta_i * (f_i - log S_i),   S_i = sum_{j: t_j >= t_i} exp(f_j).

    All public methods take and return arrays in the original (unsorted)
    order of the subjects.

    Parameters
    ----------
    time : array-like of shape (n_samples,)
        Observed times (event or censoring).

    event : array-like of shape (n_samples,)
        Event indicators: 1 if the event was observed, 0 if censored.

    Attributes
    ----------
    sort_index_ : ndarray of shape (n_samples,)
        Permutation that sorts subjects by increasing time.

    risk_set_start_ : ndarray of shape (n_samples,)
        For each sorted position, first position of its tie group: the risk
        set of that subject is every position from here to the end.

    tie_group_end_ : ndarray of shape (n_samples,)
        For each sorted position, last position of its tie group: events at
        times <= t_k are every position up to and including this one.
    """

    def __init__(self, time, event):
        self.time = np.asarray(time, dtype=float).ravel()
        self.event = np.asarray(event, dtype=float).ravel()
        self.n_samples = self.time.shape[0]
        self.n_events = int(self.event.sum())

        # stable sort so that results are reproducible with ties
        self.sort_index_ = np.argsort(self.time, kind="mergesort")
        self.time_sorted_ = self.time[self.sort_index_]
        self.event_sorted_ = self.event[self.sort_index_]
        self.risk_set_start_ = np.searchsorted(
            self.time_sorted_, self.time_sorted_, side="left"
        )
        self.tie_group_end_ = (
            np.searchsorted(self.time_sorted_, self.time_sorted_, side="right")
            - 1
        )

    # ------------------------------------------------------------------ #
    # sorting helpers and cumulative sums
    # ------------------------------------------------------------------ #

    def _to_original_order(self, values_sorted):
        """Undo the time sort (works for 1D and 2D arrays)."""
        values_original = np.empty_like(values_sorted)
        values_original[self.sort_index_] = values_sorted
        return values_original

    def _sum_over_risk_set(self, values_sorted):
        """sum_{j: t_j >= t_i} values_j, for every sorted position i."""
        reverse_cumulative_sum = np.cumsum(values_sorted[::-1], axis=0)[::-1]
        return reverse_cumulative_sum[self.risk_set_start_]

    def _sum_over_past_events(self, contributions_sorted):
        """sum_{i: t_i <= t_k} contributions_i, for every sorted position k."""
        cumulative_sum = np.cumsum(contributions_sorted, axis=0)
        return cumulative_sum[self.tie_group_end_]

    def _prepare(self, risk_scores):
        """Sorted, shifted exponentiated scores and risk-set totals.

        Scores are shifted by their maximum before exponentiation; every
        quantity returned by the public methods is invariant to that shift.
        """
        risk_scores = np.asarray(risk_scores, dtype=float).ravel()
        risk_scores_sorted = risk_scores[self.sort_index_]
        shift = risk_scores_sorted.max()
        exp_risk_scores_sorted = np.exp(risk_scores_sorted - shift)
        risk_set_totals = self._sum_over_risk_set(exp_risk_scores_sorted)
        return (
            risk_scores_sorted,
            shift,
            exp_risk_scores_sorted,
            risk_set_totals,
        )

    # ------------------------------------------------------------------ #
    # objective and derivatives
    # ------------------------------------------------------------------ #

    def log_likelihood(self, risk_scores):
        """Log partial likelihood ell(f).

        Parameters
        ----------
        risk_scores : array-like of shape (n_samples,)
            Log relative hazards f(x_i).

        Returns
        -------
        log_likelihood : float
        """
        risk_scores_sorted, shift, _, risk_set_totals = self._prepare(
            risk_scores
        )
        return float(
            np.sum(
                self.event_sorted_
                * (risk_scores_sorted - shift - np.log(risk_set_totals))
            )
        )

    def gradient(self, risk_scores):
        """Gradient of ell w.r.t. f: observed minus expected events.

        d ell / d f_k = delta_k - exp(f_k) * sum_{i: t_i <= t_k} delta_i / S_i

        Parameters
        ----------
        risk_scores : array-like of shape (n_samples,)

        Returns
        -------
        gradient : ndarray of shape (n_samples,)
        """
        _, _, exp_risk_scores_sorted, risk_set_totals = self._prepare(
            risk_scores
        )
        cumulative_inverse_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals
        )
        expected_events_sorted = (
            exp_risk_scores_sorted * cumulative_inverse_totals
        )
        return self._to_original_order(
            self.event_sorted_ - expected_events_sorted
        )

    def negative_hessian_diagonal(self, risk_scores):
        """Diagonal of -d^2 ell / d f^2 (non-negative).

        -d^2 ell / d f_k^2 = exp(f_k) A_k - exp(2 f_k) B_k, with
        A_k = sum_{t_i <= t_k} delta_i / S_i and B_k = sum_{t_i <= t_k} delta_i / S_i^2.

        Parameters
        ----------
        risk_scores : array-like of shape (n_samples,)

        Returns
        -------
        hessian_diagonal : ndarray of shape (n_samples,)
        """
        _, _, exp_risk_scores_sorted, risk_set_totals = self._prepare(
            risk_scores
        )
        cumulative_inverse_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals
        )
        cumulative_inverse_squared_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals**2
        )
        hessian_diagonal_sorted = (
            exp_risk_scores_sorted * cumulative_inverse_totals
            - exp_risk_scores_sorted**2 * cumulative_inverse_squared_totals
        )
        # tiny negative values can only come from rounding
        return self._to_original_order(np.maximum(hessian_diagonal_sorted, 0.0))

    def negative_hessian_vector_product(self, risk_scores, vectors):
        """Product (-d^2 ell / d f^2) @ vectors, without forming the Hessian.

        Parameters
        ----------
        risk_scores : array-like of shape (n_samples,)

        vectors : array-like of shape (n_samples,) or (n_samples, n_vectors)

        Returns
        -------
        product : ndarray with the same shape as `vectors`
        """
        _, _, exp_risk_scores_sorted, risk_set_totals = self._prepare(
            risk_scores
        )
        vectors = np.asarray(vectors, dtype=float)
        is_one_dimensional = vectors.ndim == 1
        vectors_sorted = (vectors[:, None] if is_one_dimensional else vectors)[
            self.sort_index_
        ]
        exp_column = exp_risk_scores_sorted[:, None]

        # T_i = sum_{j in R_i} exp(f_j) v_j
        weighted_risk_set_totals = self._sum_over_risk_set(
            exp_column * vectors_sorted
        )
        cumulative_inverse_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals
        )[:, None]
        # C_k = sum_{t_i <= t_k} delta_i T_i / S_i^2
        cumulative_weighted_terms = self._sum_over_past_events(
            (self.event_sorted_ / risk_set_totals**2)[:, None]
            * weighted_risk_set_totals
        )
        product_sorted = exp_column * (
            vectors_sorted * cumulative_inverse_totals
            - cumulative_weighted_terms
        )
        product = self._to_original_order(product_sorted)
        return product[:, 0] if is_one_dimensional else product

    def negative_hessian(self, risk_scores):
        """Dense matrix -d^2 ell / d f^2, of shape (n_samples, n_samples).

        Entry (j, k) is diag(exp(f) * A)_jk - exp(f_j + f_k) * B_{min(j, k)},
        where min(j, k) is the earlier of the two times. O(n^2) memory: use
        only when the full matrix is needed (Gaussian process, small n).

        Parameters
        ----------
        risk_scores : array-like of shape (n_samples,)

        Returns
        -------
        negative_hessian : ndarray of shape (n_samples, n_samples)
        """
        _, _, exp_risk_scores_sorted, risk_set_totals = self._prepare(
            risk_scores
        )
        cumulative_inverse_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals
        )
        cumulative_inverse_squared_totals = self._sum_over_past_events(
            self.event_sorted_ / risk_set_totals**2
        )
        positions = np.arange(self.n_samples)
        earlier_position = np.minimum.outer(positions, positions)
        negative_hessian_sorted = (
            -np.outer(exp_risk_scores_sorted, exp_risk_scores_sorted)
            * cumulative_inverse_squared_totals[earlier_position]
        )
        negative_hessian_sorted[positions, positions] += (
            exp_risk_scores_sorted * cumulative_inverse_totals
        )
        # sorted position of each original subject
        sorted_position_of = np.empty(self.n_samples, dtype=int)
        sorted_position_of[self.sort_index_] = positions
        return negative_hessian_sorted[
            np.ix_(sorted_position_of, sorted_position_of)
        ]
