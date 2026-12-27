"""One-day Value at Risk and Expected Shortfall forecasts.

Conventions used everywhere in the package:

- `returns` are daily log returns.
- VaR and ES are positive numbers, expressed as losses. Day t is an exception when
  r_t < -VaR_t.
- The forecast for day t only uses returns up to day t - 1.
- `pit` is the forecast distribution evaluated at the realised return, F_t(r_t). The
  Expected Shortfall test needs it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import optimize, signal, stats
from scipy.special import gammaln

LEVELS = (0.01, 0.025)


@dataclass
class Forecast:
    """VaR and ES for each tail probability (one column per level), plus the PIT."""

    var: pd.DataFrame
    es: pd.DataFrame
    pit: pd.Series

    def between(self, start: str, end: str) -> Forecast:
        return Forecast(
            self.var.loc[start:end], self.es.loc[start:end], self.pit.loc[start:end]
        )


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def normal_var_es(alpha: float) -> tuple[float, float]:
    """VaR and ES of a standard normal variable, as positive losses."""

    q = stats.norm.ppf(alpha)

    return -q, stats.norm.pdf(q) / alpha


def student_var_es(alpha: float, nu: float) -> tuple[float, float]:
    """VaR and ES of a Student t variable rescaled to unit variance."""

    q = stats.t.ppf(alpha, nu)
    scale = np.sqrt((nu - 2) / nu)

    # Closed form for the tail mean of a Student t, see McNeil, Frey, Embrechts (2015).
    es = stats.t.pdf(q, nu) / alpha * (nu + q**2) / (nu - 1)

    return -q * scale, es * scale


def _parametric(
    returns: pd.Series, sigma: np.ndarray, start: int, levels: Sequence[float]
) -> Forecast:
    """Forecast from a volatility path, with normal innovations."""

    index = returns.index[start:]
    r = returns.to_numpy()[start:]

    var = {a: sigma * normal_var_es(a)[0] for a in levels}
    es = {a: sigma * normal_var_es(a)[1] for a in levels}

    return Forecast(
        pd.DataFrame(var, index=index),
        pd.DataFrame(es, index=index),
        pd.Series(stats.norm.cdf(r / sigma), index=index),
    )


# ---------------------------------------------------------------------------
# Historical simulation and simple volatility models
# ---------------------------------------------------------------------------


def _empirical(
    sample: np.ndarray, levels: Sequence[float]
) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
    """Empirical VaR and ES, row by row, for a 2D array of past observations."""

    var, es = {}, {}

    for a in levels:
        q = np.quantile(sample, a, axis=1)
        tail = sample <= q[:, None]

        var[a] = -q
        es[a] = -(sample * tail).sum(axis=1) / tail.sum(axis=1)

    return var, es


def historical(
    returns: pd.Series, window: int = 250, levels: Sequence[float] = LEVELS
) -> Forecast:
    """Historical simulation: the empirical distribution of the last `window` days."""

    r = returns.to_numpy()

    # past[i] holds r[i : i + window], the information available for day i + window.
    past = sliding_window_view(r[:-1], window)
    index = returns.index[window:]

    var, es = _empirical(past, levels)
    pit = (past <= r[window:, None]).mean(axis=1)

    return Forecast(
        pd.DataFrame(var, index=index),
        pd.DataFrame(es, index=index),
        pd.Series(pit, index=index),
    )


def gaussian(
    returns: pd.Series, window: int = 250, levels: Sequence[float] = LEVELS
) -> Forecast:
    """Normal distribution with the volatility of the last `window` days (zero mean)."""

    squares = returns.pow(2).rolling(window).mean().shift(1)
    sigma = np.sqrt(squares.to_numpy()[window:])

    return _parametric(returns, sigma, window, levels)


def ewma(
    returns: pd.Series,
    decay: float = 0.94,
    burn_in: int = 250,
    levels: Sequence[float] = LEVELS,
) -> Forecast:
    """RiskMetrics: exponentially weighted variance and normal innovations."""

    r = returns.to_numpy()
    start = np.mean(r[:burn_in] ** 2)

    # s[t + 1] = decay * s[t] + (1 - decay) * r[t]^2, run as a linear filter.
    x = (1 - decay) * r[burn_in:-1] ** 2
    s = signal.lfilter([1.0], [1.0, -decay], x, zi=[decay * start])[0]
    variance = np.concatenate([[start], s])

    return _parametric(returns, np.sqrt(variance), burn_in, levels)


# ---------------------------------------------------------------------------
# GARCH(1,1) with Student t innovations
# ---------------------------------------------------------------------------


@dataclass
class Garch:
    omega: float
    alpha: float
    beta: float
    nu: float


def garch_variance(r: np.ndarray, p: Garch, start: float) -> np.ndarray:
    """Conditional variances: element t uses r[:t] only. One more element than `r`."""

    # s[t + 1] = omega + alpha * r[t]^2 + beta * s[t]
    x = p.omega + p.alpha * r**2
    s = signal.lfilter([1.0], [1.0, -p.beta], x, zi=[p.beta * start])[0]

    return np.concatenate([[start], s])


def _neg_loglik(theta: np.ndarray, r: np.ndarray, start: float) -> float:
    p = Garch(*theta)
    s = garch_variance(r, p, start)[:-1]

    c = gammaln((p.nu + 1) / 2) - gammaln(p.nu / 2) - 0.5 * np.log(np.pi * (p.nu - 2))
    ll = c - 0.5 * np.log(s) - (p.nu + 1) / 2 * np.log1p(r**2 / (s * (p.nu - 2)))

    return -ll.sum()


def fit_garch(r: np.ndarray, guess: Garch | None = None) -> Garch:
    """Maximum likelihood estimate of a zero-mean GARCH(1,1) with Student t errors."""

    # Percent returns keep the optimiser away from tiny numbers.
    x = 100 * np.asarray(r)
    start = x.var()

    if guess is None:
        theta0 = [0.05 * start, 0.08, 0.90, 8.0]
    else:
        theta0 = [guess.omega * 1e4, guess.alpha, guess.beta, guess.nu]

    # SLSQP may step slightly outside the bounds before clipping, which is harmless.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Values in x were outside bounds")

        result = optimize.minimize(
            _neg_loglik,
            theta0,
            args=(x, start),
            method="SLSQP",
            bounds=[(1e-6, 10 * start), (1e-6, 0.5), (0.0, 0.999), (2.1, 100.0)],
            constraints=[{"type": "ineq", "fun": lambda t: 0.999 - t[1] - t[2]}],
            options={"ftol": 1e-10, "maxiter": 500},
        )

    omega, alpha, beta, nu = result.x

    return Garch(omega / 1e4, alpha, beta, nu)


def filtered_and_garch(
    returns: pd.Series,
    window: int = 1000,
    refit: int = 20,
    levels: Sequence[float] = LEVELS,
) -> tuple[Forecast, Forecast, pd.DataFrame]:
    """GARCH-t forecasts and filtered historical simulation, from the same fits.

    Every `refit` days the model is estimated on the last `window` returns. Between two
    fits the parameters are frozen but the variance keeps updating with each new return.
    Filtered historical simulation scales the empirical quantile of the standardised
    residuals of the window by the forecast volatility (Barone-Adesi et al., 1999).
    """

    r = returns.to_numpy()
    n = len(r)

    out = {
        "fhs": {"var": [], "es": [], "pit": []},
        "garch": {"var": [], "es": [], "pit": []},
    }
    fits, guess = [], None

    for k in range(window, n, refit):
        end = min(k + refit, n)
        past = r[k - window : k]

        p = fit_garch(past, guess)
        guess = p
        fits.append((returns.index[k], p.omega, p.alpha, p.beta, p.nu))

        # Variances for days k .. end - 1, each using returns before that day only.
        s = garch_variance(r[k - window : end - 1], p, past.var())
        sigma = np.sqrt(s[window:])
        z_past = past / np.sqrt(s[:window])
        z_now = r[k:end] / sigma

        # GARCH-t: parametric quantiles of the standardised Student t.
        g_var = np.column_stack([sigma * student_var_es(a, p.nu)[0] for a in levels])
        g_es = np.column_stack([sigma * student_var_es(a, p.nu)[1] for a in levels])
        unit = np.sqrt((p.nu - 2) / p.nu)

        out["garch"]["var"].append(g_var)
        out["garch"]["es"].append(g_es)
        out["garch"]["pit"].append(stats.t.cdf(z_now / unit, p.nu))

        # Filtered historical simulation: empirical quantiles of the residuals.
        z_var, z_es = _empirical(z_past[None, :], levels)

        out["fhs"]["var"].append(np.outer(sigma, [z_var[a][0] for a in levels]))
        out["fhs"]["es"].append(np.outer(sigma, [z_es[a][0] for a in levels]))
        out["fhs"]["pit"].append((z_past[None, :] <= z_now[:, None]).mean(axis=1))

    index = returns.index[window:]

    def build(d: dict) -> Forecast:
        return Forecast(
            pd.DataFrame(np.vstack(d["var"]), index=index, columns=list(levels)),
            pd.DataFrame(np.vstack(d["es"]), index=index, columns=list(levels)),
            pd.Series(np.concatenate(d["pit"]), index=index),
        )

    params = pd.DataFrame(
        fits, columns=["date", "omega", "alpha", "beta", "nu"]
    ).set_index("date")

    return build(out["fhs"]), build(out["garch"]), params
