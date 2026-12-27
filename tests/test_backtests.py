"""Backtests checked against hand formulas, published tables and simulation."""

import numpy as np
import pytest
from scipy import stats

from varbt.backtests import (
    PLUS_FACTOR,
    christoffersen,
    es_test,
    kupiec,
    traffic_light,
)

# ---------------------------------------------------------------------------
# Kupiec
# ---------------------------------------------------------------------------


def test_kupiec_matches_hand_computation():
    # 10 exceptions in 500 days against a 1% VaR, written out in full.
    hits = np.zeros(500, dtype=bool)
    hits[:10] = True

    p_hat = 10 / 500
    expected = -2 * (
        490 * np.log(0.99)
        + 10 * np.log(0.01)
        - 490 * np.log(1 - p_hat)
        - 10 * np.log(p_hat)
    )

    result = kupiec(hits, 0.01)

    assert result.statistic == pytest.approx(expected)
    assert result.pvalue == pytest.approx(stats.chi2.sf(expected, 1))


def test_kupiec_handles_zero_exceptions():
    # With no exception the statistic is -2 n log(1 - alpha).
    result = kupiec(np.zeros(250, dtype=bool), 0.01)

    assert result.statistic == pytest.approx(-2 * 250 * np.log(0.99))


def test_kupiec_size_is_close_to_five_percent():
    rng = np.random.default_rng(0)
    pvalues = [kupiec(rng.random(1000) < 0.01, 0.01).pvalue for _ in range(4000)]

    assert np.mean(np.array(pvalues) < 0.05) == pytest.approx(0.05, abs=0.015)


# ---------------------------------------------------------------------------
# Christoffersen
# ---------------------------------------------------------------------------


def test_independence_equals_g_test_on_transition_table():
    # The independence LR is the likelihood ratio (G) test of the 2x2 table of
    # transitions, which scipy computes independently.
    rng = np.random.default_rng(1)
    hits = rng.random(2000) < 0.05
    hits[1:][hits[:-1]] |= rng.random(hits[:-1].sum()) < 0.3  # add clustering

    result = christoffersen(hits, 0.05)
    g, p, _, _ = stats.chi2_contingency(
        result.transitions, correction=False, lambda_="log-likelihood"
    )

    assert result.independence.statistic == pytest.approx(g)
    assert result.independence.pvalue == pytest.approx(p)


def test_transition_counts():
    hits = np.array([0, 1, 1, 0, 0, 1, 0])
    t = christoffersen(hits, 0.1).transitions

    assert t.tolist() == [[1, 2], [2, 1]]


def test_clusters_are_detected_and_iid_hits_are_not():
    rng = np.random.default_rng(2)

    iid = rng.random(5000) < 0.01

    # Same number of exceptions, but they come in groups of five days.
    clustered = np.zeros(5000, dtype=bool)
    for start in rng.choice(np.arange(0, 5000, 10), iid.sum() // 5, replace=False):
        clustered[start : start + 5] = True

    assert christoffersen(iid, 0.01).independence.pvalue > 0.05
    assert christoffersen(clustered, 0.01).independence.pvalue < 1e-6


def test_conditional_coverage_adds_both_statistics():
    rng = np.random.default_rng(3)
    hits = rng.random(1500) < 0.02

    c = christoffersen(hits, 0.01)
    u = kupiec(hits, 0.01)

    assert c.conditional_coverage.statistic == pytest.approx(
        u.statistic + c.independence.statistic
    )


# ---------------------------------------------------------------------------
# Basel traffic light
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exceptions, cumulative, zone",
    [
        # Basel Committee (1996), Table 1, 250 observations, 99% VaR.
        (0, 0.0811, "green"),
        (4, 0.8922, "green"),
        (5, 0.9588, "yellow"),
        (7, 0.9960, "yellow"),
        (9, 0.9997, "yellow"),
        (10, 0.9999, "red"),
    ],
)
def test_traffic_light_matches_basel_table(exceptions, cumulative, zone):
    assert stats.binom.cdf(exceptions, 250, 0.01) == pytest.approx(cumulative, abs=6e-5)
    assert traffic_light(exceptions) == zone


def test_plus_factors_cover_the_yellow_zone():
    yellow = [k for k in range(15) if traffic_light(k) == "yellow"]

    assert yellow == sorted(PLUS_FACTOR)


# ---------------------------------------------------------------------------
# Expected Shortfall test
# ---------------------------------------------------------------------------


def test_es_test_moments_match_simulation():
    # Mean and variance of H under a correct model, checked by simulation.
    alpha = 0.025
    u = np.random.default_rng(4).random(2_000_000)
    h = np.where(u <= alpha, (alpha - u) / alpha, 0.0)

    assert h.mean() == pytest.approx(alpha / 2, rel=0.01)
    assert h.var() == pytest.approx(alpha * (1 / 3 - alpha / 4), rel=0.01)


def test_es_test_size_and_power():
    rng = np.random.default_rng(5)
    alpha, n, runs = 0.025, 2500, 2000

    # Correct model: PIT uniform.
    size = np.mean([es_test(rng.random(n), alpha).pvalue < 0.05 for _ in range(runs)])

    # Forecast volatility 20% too low: losses beyond VaR are underestimated.
    x = 1.25 * rng.standard_normal((200, n))
    z = [es_test(stats.norm.cdf(row), alpha).statistic for row in x]

    assert size == pytest.approx(0.05, abs=0.015)
    assert np.mean(np.array(z) > 1.96) > 0.9
