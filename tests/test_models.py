"""Models checked against closed forms, simulation and a look-ahead test."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from varbt.backtests import kupiec
from varbt.models import (
    Garch,
    ewma,
    filtered_and_garch,
    fit_garch,
    garch_variance,
    gaussian,
    historical,
    normal_var_es,
    student_var_es,
)


def series(x: np.ndarray) -> pd.Series:
    return pd.Series(x, index=pd.bdate_range("2000-01-03", periods=len(x)))


def simulate_garch(p: Garch, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = stats.t.rvs(p.nu, size=n, random_state=rng) * np.sqrt((p.nu - 2) / p.nu)
    r, s = np.empty(n), p.omega / (1 - p.alpha - p.beta)

    for t in range(n):
        r[t] = np.sqrt(s) * z[t]
        s = p.omega + p.alpha * r[t] ** 2 + p.beta * s

    return r


TRUE = Garch(omega=2e-6, alpha=0.08, beta=0.90, nu=6.0)

# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def test_normal_var_es_known_values():
    var, es = normal_var_es(0.01)

    assert var == pytest.approx(2.326348, abs=1e-6)
    assert es == pytest.approx(2.665214, abs=1e-6)


@pytest.mark.parametrize("nu", [3.0, 5.0, 10.0, 50.0])
@pytest.mark.parametrize("alpha", [0.01, 0.025])
def test_student_es_matches_numerical_integration(nu, alpha):
    var, es = student_var_es(alpha, nu)
    scale = np.sqrt((nu - 2) / nu)

    # ES = -E[X | X <= -VaR] for X = scale * T.
    tail, _ = integrate.quad(
        lambda x: x * stats.t.pdf(x / scale, nu) / scale, -np.inf, -var
    )

    assert stats.t.cdf(-var / scale, nu) == pytest.approx(alpha)
    assert es == pytest.approx(-tail / alpha, rel=1e-6)


def test_gaussian_uses_the_past_window_only():
    r = series(np.random.default_rng(0).normal(0, 0.01, 400))
    f = gaussian(r, window=250)

    day = r.index[300]
    sigma = np.sqrt(np.mean(r.iloc[50:300] ** 2))

    assert f.var.loc[day, 0.01] == pytest.approx(2.326348 * sigma, rel=1e-6)


def test_ewma_recursion():
    r = series(np.random.default_rng(1).normal(0, 0.01, 300))
    f = ewma(r, decay=0.94, burn_in=250)

    s = np.mean(r.iloc[:250] ** 2)
    for x in r.iloc[250:260]:
        s = 0.94 * s + 0.06 * x**2

    sigma = f.var[0.01].iloc[10] / normal_var_es(0.01)[0]

    assert sigma == pytest.approx(np.sqrt(s), rel=1e-10)


def test_historical_var_and_es_on_a_known_window():
    # A window of 1..100 losses: the 5% quantile and the tail mean are easy by hand.
    r = series(np.concatenate([-np.arange(1, 101) / 100, [0.0]]))
    f = historical(r, window=100, levels=[0.05])

    assert f.var[0.05].iloc[0] == pytest.approx(-np.quantile(r.iloc[:100], 0.05))
    assert f.es[0.05].iloc[0] == pytest.approx(np.mean(np.arange(96, 101) / 100))


# ---------------------------------------------------------------------------
# GARCH
# ---------------------------------------------------------------------------


def test_garch_variance_matches_loop():
    r = np.random.default_rng(2).normal(0, 0.01, 50)
    s = garch_variance(r, TRUE, 1e-4)

    expected = [1e-4]
    for x in r:
        expected.append(TRUE.omega + TRUE.alpha * x**2 + TRUE.beta * expected[-1])

    assert s == pytest.approx(np.array(expected), rel=1e-12)


def test_garch_fit_recovers_simulated_parameters():
    r = simulate_garch(TRUE, 8000, seed=3)
    p = fit_garch(r)

    assert p.alpha == pytest.approx(TRUE.alpha, abs=0.025)
    assert p.beta == pytest.approx(TRUE.beta, abs=0.03)
    assert p.nu == pytest.approx(TRUE.nu, abs=1.5)
    assert p.omega / (1 - p.alpha - p.beta) == pytest.approx(1e-4, rel=0.3)


def test_correct_model_passes_its_backtest():
    r = series(simulate_garch(TRUE, 4000, seed=4))
    _, garch, _ = filtered_and_garch(r, window=1000, refit=50)

    hits = r.loc[garch.var.index] < -garch.var[0.01]

    assert kupiec(hits.to_numpy(), 0.01).pvalue > 0.05


def test_historical_coverage_on_iid_data():
    r = series(stats.t.rvs(4, size=20000, random_state=5) * 0.01)
    f = historical(r, window=500)

    hits = r.loc[f.var.index] < -f.var[0.025]

    assert hits.mean() == pytest.approx(0.025, abs=0.003)


# ---------------------------------------------------------------------------
# No look-ahead
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["hs", "normal", "ewma", "garch", "fhs"])
def test_forecasts_ignore_today_and_the_future(model):
    rng = np.random.default_rng(6)
    r = series(rng.normal(0, 0.01, 1300))

    # Change the returns from day `cut` onwards, including day `cut` itself.
    cut = 1150
    shocked = r.copy()
    shocked.iloc[cut:] = rng.normal(0, 0.05, len(r) - cut)

    def run(x):
        if model == "hs":
            return historical(x, 250)
        if model == "normal":
            return gaussian(x, 250)
        if model == "ewma":
            return ewma(x)
        fhs, garch, _ = filtered_and_garch(x, window=1000, refit=20)
        return garch if model == "garch" else fhs

    a, b = run(r), run(shocked)
    day = r.index[cut]

    pd.testing.assert_frame_equal(a.var.loc[:day], b.var.loc[:day])
    pd.testing.assert_frame_equal(a.es.loc[:day], b.es.loc[:day])

    # The change is visible the next day, so the test does compare something.
    assert not np.allclose(a.var.loc[day:].iloc[1:], b.var.loc[day:].iloc[1:])
