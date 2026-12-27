"""Backtests of VaR and ES forecasts.

- Kupiec (1995): is the number of exceptions compatible with the VaR level?
- Christoffersen (1998): do exceptions arrive independently, or in clusters?
- Basel traffic light (1996): the supervisory zone given the exceptions of the last 250 days.
- Du and Escanciano (2017): is the size of the losses beyond VaR right, which is what an
  ES forecast claims to measure?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

# Basel Committee (1996), Table 2: increase of the capital multiplier in the yellow zone.
PLUS_FACTOR = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}


@dataclass
class Test:
    statistic: float
    pvalue: float


@dataclass
class Christoffersen:
    transitions: np.ndarray  # [[n00, n01], [n10, n11]]
    independence: Test
    conditional_coverage: Test


def _bernoulli_loglik(successes: float, trials: float, p: float) -> float:
    # xlogy returns 0 for 0 * log(0), the right limit when a count is zero.
    return xlogy(successes, p) + xlogy(trials - successes, 1 - p)


def kupiec(hits: np.ndarray, alpha: float) -> Test:
    """Proportion of failures test: likelihood ratio, chi-squared with 1 degree."""

    hits = np.asarray(hits, dtype=bool)
    n, x = len(hits), hits.sum()

    lr = -2 * (_bernoulli_loglik(x, n, alpha) - _bernoulli_loglik(x, n, x / n))

    return Test(lr, stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray, alpha: float) -> Christoffersen:
    """Independence and conditional coverage tests, with a first-order Markov chain."""

    hits = np.asarray(hits, dtype=int)
    before, after = hits[:-1], hits[1:]

    t = np.array(
        [
            [
                np.sum((before == 0) & (after == 0)),
                np.sum((before == 0) & (after == 1)),
            ],
            [
                np.sum((before == 1) & (after == 0)),
                np.sum((before == 1) & (after == 1)),
            ],
        ]
    )

    # Under independence the exception probability does not depend on yesterday.
    rows = t.sum(axis=1)
    pi = t[:, 1].sum() / t.sum()
    pi_0 = t[0, 1] / rows[0] if rows[0] else 0.0
    pi_1 = t[1, 1] / rows[1] if rows[1] else 0.0

    restricted = _bernoulli_loglik(t[:, 1].sum(), t.sum(), pi)
    markov = _bernoulli_loglik(t[0, 1], rows[0], pi_0) + _bernoulli_loglik(
        t[1, 1], rows[1], pi_1
    )

    lr_ind = -2 * (restricted - markov)
    lr_cc = kupiec(hits, alpha).statistic + lr_ind

    return Christoffersen(
        t,
        Test(lr_ind, stats.chi2.sf(lr_ind, 1)),
        Test(lr_cc, stats.chi2.sf(lr_cc, 2)),
    )


def traffic_light(exceptions: int, days: int = 250, alpha: float = 0.01) -> str:
    """Basel zone: green below 95% cumulative probability, red from 99.99%."""

    p = stats.binom.cdf(exceptions, days, alpha)

    if p < 0.95:
        return "green"

    return "yellow" if p < 0.9999 else "red"


def es_test(pit: np.ndarray, alpha: float) -> Test:
    """Unconditional ES backtest of Du and Escanciano (2017).

    H_t = (alpha - u_t) / alpha when u_t <= alpha, else 0, where u_t is the PIT. If the
    forecast distribution is right, H has mean alpha / 2 and variance
    alpha * (1/3 - alpha/4). A positive statistic means losses beyond VaR are larger
    than forecast.
    """

    u = np.asarray(pit, dtype=float)
    h = np.where(u <= alpha, (alpha - u) / alpha, 0.0)

    z = np.sqrt(len(u)) * (h.mean() - alpha / 2) / np.sqrt(alpha * (1 / 3 - alpha / 4))

    return Test(z, 2 * stats.norm.sf(abs(z)))


def rolling_exceptions(hits: pd.Series, days: int = 250) -> pd.Series:
    """Exceptions over the last `days` days, as a supervisor counts them."""

    return hits.astype(int).rolling(days).sum().dropna()
