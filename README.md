# VaR and Expected Shortfall backtesting

A bank must show every day that its Value at Risk model is right, and since the FRTB reform it also
reports Expected Shortfall. This project forecasts both with six standard models on the S&P 500 over 29
years, then runs the tests a model validation team or a supervisor would run on them.

![Results](results/var_backtest.png)

## Which model survives?

7,300 trading days, January 1994 to December 2022, one-day horizon, long position in the index. At 99%,
a correct model should be breached on about 73 days. At 97.5%, on about 182.5 days.

**99% VaR**

| Model | Exceptions | Rate | Kupiec p | Independence p | Cond. coverage p | ES test z | ES test p | Mean VaR |
|---|---|---|---|---|---|---|---|---|
| Historical 250d | 128 | 1.75% | < 0.001 | < 0.001 | < 0.001 | 6.49 | < 0.001 | 2.87% |
| Historical 500d | 123 | 1.68% | < 0.001 | < 0.001 | < 0.001 | 6.00 | < 0.001 | 2.96% |
| Normal 250d | 188 | 2.58% | < 0.001 | < 0.001 | < 0.001 | 19.34 | < 0.001 | 2.50% |
| EWMA 0.94 | 165 | 2.26% | < 0.001 | 0.017 | < 0.001 | 15.28 | < 0.001 | 2.39% |
| GARCH(1,1)-t | 100 | 1.37% | 0.003 | 0.015 | 0.001 | 3.35 | 0.001 | 2.65% |
| Filtered HS | 91 | 1.25% | 0.041 | 0.140 | 0.042 | 2.30 | 0.021 | 2.78% |

**97.5% VaR and ES** (the FRTB confidence level)

| Model | Exceptions | Rate | Kupiec p | Independence p | Cond. coverage p | ES test z | ES test p | Mean VaR |
|---|---|---|---|---|---|---|---|---|
| Historical 250d | 253 | 3.47% | < 0.001 | < 0.001 | < 0.001 | 5.38 | < 0.001 | 2.22% |
| Historical 500d | 246 | 3.37% | < 0.001 | < 0.001 | < 0.001 | 5.58 | < 0.001 | 2.28% |
| Normal 250d | 268 | 3.67% | < 0.001 | < 0.001 | < 0.001 | 12.78 | < 0.001 | 2.11% |
| EWMA 0.94 | 279 | 3.82% | < 0.001 | 0.471 | < 0.001 | 11.57 | < 0.001 | 2.02% |
| GARCH(1,1)-t | 238 | 3.26% | < 0.001 | 0.653 | < 0.001 | 4.84 | < 0.001 | 2.08% |
| Filtered HS | 203 | 2.78% | 0.131 | 0.336 | 0.201 | 2.04 | 0.041 | 2.22% |

A positive ES test statistic means that losses beyond the VaR are larger than the model expects.

- **Every model underestimates the risk.** All six have more exceptions than promised, and the ES test
  is positive for all of them.
- **Filtered historical simulation is the only model that passes the VaR tests at 97.5%.** It is still
  rejected at the 5% level at 99% (Kupiec p = 0.041) and on Expected Shortfall at both levels, although
  much less clearly than the others.
- **Being right is a matter of timing, not of size.** Filtered HS has fewer exceptions than 500-day
  historical simulation with a lower average VaR (2.78% against 2.96%): its VaR is high when volatility is
  high, instead of high for a fixed calendar period.
- **Plain historical simulation fails on independence.** Its exceptions come in clusters, because a
  250-day window reacts to a crisis only after several breaches, then keeps the crisis in memory for a
  year after it ends (top chart).
- **Normal models fail on the tail.** EWMA tracks volatility well enough to pass the independence test at
  97.5%, but a normal tail is too thin: 165 exceptions at 99% instead of 73.

## The supervisor's view

Basel traffic light at 99%, computed on every 250-day window of the sample (7,051 windows per model).

| Model | Green | Yellow | Red | Worst 250 days | Exceptions in 2008 | Exceptions in 2020 |
|---|---|---|---|---|---|---|
| Historical 250d | 59.0% | 33.1% | 7.8% | 15 | 13 | 8 |
| Historical 500d | 58.3% | 31.9% | 9.8% | 21 | 21 | 10 |
| Normal 250d | 45.4% | 33.5% | 21.0% | 25 | 24 | 14 |
| EWMA 0.94 | 33.4% | 57.8% | 8.8% | 13 | 9 | 12 |
| GARCH(1,1)-t | 71.5% | 27.4% | 1.1% | 11 | 6 | 4 |
| Filtered HS | 84.6% | 14.3% | 1.1% | 11 | 5 | 4 |

Even a correct model leaves the green zone in 10.8% of windows, because the yellow zone starts at 5
exceptions. Filtered HS is close to that (15.4% outside green), while plain historical simulation is out
of the green zone 41% of the time and would carry a capital add-on for long periods.

## Method

| Model | Forecast for day t |
|---|---|
| Historical 250d, 500d | Empirical quantile and tail mean of the last 250 or 500 returns |
| Normal 250d | Normal distribution, volatility of the last 250 returns |
| EWMA 0.94 | Normal distribution, RiskMetrics exponentially weighted volatility |
| GARCH(1,1)-t | GARCH(1,1) volatility, Student t innovations, quantiles in closed form |
| Filtered HS | GARCH volatility times the empirical quantile of the standardised residuals |

| Test | Question it answers | Reference |
|---|---|---|
| Kupiec | Is the number of exceptions compatible with the VaR level? | Kupiec (1995) |
| Christoffersen independence | Is an exception more likely the day after another one? | Christoffersen (1998) |
| Conditional coverage | Both questions at once (chi-squared with 2 degrees) | Christoffersen (1998) |
| Traffic light | Green, yellow or red zone for the last 250 days | Basel Committee (1996) |
| ES test | Is the average size of the losses beyond VaR right? | Du and Escanciano (2017) |

Implementation notes:

- The forecast for day t only uses returns up to day t - 1. A test changes all returns from a given day
  onwards and checks that every forecast up to that day is unchanged.
- The GARCH model is estimated by maximum likelihood on the last 1,000 days and re-estimated every 20
  days (366 fits). Between two fits the parameters are frozen but the volatility keeps updating. Median
  estimates: alpha 0.084, beta 0.892, 6.2 degrees of freedom.
- The ES test uses the probability integral transform u_t = F_t(r_t). Each model provides it: the
  empirical rank for historical simulation, the normal or Student t distribution function otherwise.
- Variance recursions run as linear filters (`scipy.signal.lfilter`), so the whole study takes a few
  seconds.

## How the code is checked

| Component | Independent reference |
|---|---|
| Kupiec statistic | Likelihood ratio written out by hand, and a 5% rejection rate on 4,000 simulated correct models |
| Christoffersen independence | Equal to scipy's G-test on the 2x2 table of transitions |
| Traffic light | Cumulative probabilities and zones of the Basel Committee (1996) table |
| ES test | Mean and variance of the test variable by simulation, 5% size, power against a too low volatility |
| Student t ES | Numerical integration of the tail |
| GARCH estimation | Recovers the parameters of a simulated GARCH-t series, and the recursion matches a plain loop |
| All models | No look-ahead test |

## Limits

- One index and one long position. A bank's portfolio holds options and many risk factors, where
  revaluation and the choice of factors matter as much as the volatility model.
- Price index without dividends, log returns, and a zero expected return in the parametric models.
- The GARCH model is symmetric. A model with a leverage effect (GJR-GARCH) would raise the VaR after
  falls and would probably reduce the exceptions.
- The tests treat forecasts as given and ignore the estimation error of the models, which can distort
  their size.
- Six models and five tests are compared, so a few small p-values could appear by chance. The window
  lengths and the decay factor are the textbook values, fixed before looking at the results.
- The ES test is unconditional: it does not check whether large tail losses come in clusters.

## Run it

```bash
pip install -e ".[dev]"
pytest
varbt --out results
```

This writes `backtests.csv`, `traffic_light.csv`, `garch_parameters.csv` and the chart in `results/`.
The backtest tables are identical on Python 3.10 and 3.13. In a few calm windows where the GARCH degrees
of freedom exceed 30, the likelihood is flat and the estimate can move by a few tenths between SciPy
versions.

## Data

S&P 500 closes from the [skfolio](https://github.com/skfolio/skfolio) example datasets (BSD 3-Clause),
downloaded on first run and not stored here.

## References

- Barone-Adesi, G., Giannopoulos, K., Vosper, L. (1999). VaR without correlations for portfolios of
  derivative securities. *Journal of Futures Markets*, 19(5).
- Basel Committee on Banking Supervision (1996). Supervisory framework for the use of "backtesting" in
  conjunction with the internal models approach to market risk capital requirements.
- Basel Committee on Banking Supervision (2019). Minimum capital requirements for market risk.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for speculative prices and
  rates of return. *Review of Economics and Statistics*, 69(3).
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4).
- Du, Z., Escanciano, J. C. (2017). Backtesting expected shortfall: accounting for tail risk.
  *Management Science*, 63(4).
- J.P. Morgan and Reuters (1996). *RiskMetrics Technical Document*, 4th edition.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of
  Derivatives*, 3(2).
- McNeil, A., Frey, R., Embrechts, P. (2015). *Quantitative Risk Management*, revised edition. Princeton
  University Press.
