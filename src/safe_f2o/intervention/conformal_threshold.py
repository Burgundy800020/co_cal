import numpy as np


def conformal_quantile(scores, alpha):
    """Finite-sample-corrected (1-alpha) quantile of calibration nonconformity scores."""
    scores = np.asarray(scores)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def weighted_conformal_quantile(scores, weights, alpha, test_weight=None):
    """Weighted (1-alpha) quantile of nonconformity scores, with the test point's weight placed at
    +inf (weighted split conformal, Tibshirani et al. 2019).

    Returns the smallest score s_j with  sum_{i: s_i <= s_j} w_i / (sum_i w_i + w_test) >= 1 - alpha,
    or the largest score if that level is unreachable. `test_weight` defaults to the mean weight, so
    equal weights give the standard rule: the ceil((n+1)(1-alpha))-th smallest score.
    """
    s, w = np.asarray(scores, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    w_test = w.mean() if test_weight is None else float(test_weight)
    order = np.argsort(s, kind="stable")
    s, w = s[order], w[order]
    cdf = np.cumsum(w) / (w.sum() + w_test)
    j = int(np.searchsorted(cdf, 1.0 - alpha - 1e-12))  # first index with cdf >= 1 - alpha
    return float(s[min(j, len(s) - 1)])
